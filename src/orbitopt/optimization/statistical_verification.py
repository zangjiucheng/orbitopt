"""Independent statistical verification of uncertainty-aware solutions (E16-08).

An E16 solver reports a design and, depending on the solver, its own sample
statistics, a fitted surrogate, or a dual certificate. None of that is
evidence: the samples were chosen to fit, the surrogate was tuned where the
solver looked, and a dual certificate only binds if every premise behind it
holds. This module audits a solution *independently*: it draws its own seeded
out-of-sample scenarios from the laws the problem itself declares, scores the
candidate against the embedded deterministic problem — the reference
simulator — through ``evaluate`` alone, and searches the declared uncertainty
sets adversarially for counterexamples. It reads no solver state, no surrogate
and no internal sample, so a solver cannot pass it by construction.

Three kinds of evidence are kept apart, because they mean different things:

* **Numerical falsification** — a concrete scenario where the solution fails:
  a drawn or adversarially found ``xi`` that breaks a hard constraint, a
  recorded worst case the adversary beats, a claimed value the simulator
  contradicts at a searched point. One counterexample refutes, forever, and
  the trace carrying it is written into the artifact.
* **Statistical certificates** — finite-sample bounds from the independent
  sample: one-sided and two-sided Clopper-Pearson bounds on violation
  probabilities, direct joint and Bonferroni joint-feasibility bounds, a
  Student-t and bootstrap interval on an expected objective, a bootstrap
  interval on a CVaR, the VaR of the same sample, a bootstrap interval on a
  mean-variance plug-in, a Hoeffding interval when a value range is declared,
  and, for a declared ambiguity set, exact or interval-backed expectations
  under laws the verifier constructs *inside* the set — every one a lower
  bound on the DRO value. They certify at a stated confidence and sample size
  and can say ``inconclusive``; they never certify a tail bound for free.
* **Analytical certificates** — what the solver claims (a duality gap, a KKT
  system, a dual LP bound). This verifier records them and names them; a
  sampler can neither confirm nor refute one. Only the guard's deterministic
  certificates (``optimization.verification.certificates``) check such things.

Every risk operator the IR declares gets one of these routines — expectation,
worst case, CVaR (with VaR), mean-variance, chance, DRO, and identity at the
nominal scenario — and the report carries a ``coverage:`` check per item
naming the routine. An operator this verifier does not implement fails the
audit with an explicit ``operator_unverified`` finding: nothing is ever
quietly graded by nominal substitution.

A candidate read from a solver result is also graded as a run (tier
``run_record``): its worst-case claims are read from the scenarios the result
records, a run that did not converge is ``rejected``, and a run that claims
nothing for the statistic its objective is scored by is ``not_assessed``. A
bare design, with no run behind it, is graded against the problem alone.

Verdicts: ``falsified`` (a trace exists), else ``rejected`` (an independent
bound contradicts a claim or the declared risk level, or the run did not
converge), else ``not_assessed`` (a run's result claims nothing to test, or
nothing gradeable ran), else ``inconclusive`` (the sample cannot decide *or*
the contract has an open gap), else ``qualified``. Each check in the report
carries the tier and the sample size behind it.

The **fail-closed verification contract** (E16C-02) is what makes
``qualified`` mean something: a pass requires decisive passing evidence, no
refutation, every claimed number tested, and an empty *contract gap* list.
A gap is a structured record that the contract could not be fully graded —
sampling the contract needs was skipped, a declared operator this verifier
does not grade, a worst-case check that never ran, a claim left untestable,
corrupted claim values, or an internal failure of the audit itself. Gaps are
written in ``contract.gaps`` and can only ever pull a verdict down to
``inconclusive`` or below; a missing check can never pull one up.
``verification_contract_errors`` asserts the contract on the finished
document, and both the artifact writer and reader refuse a violation.
Certificate tiers on the artifact — ``ANALYTICAL_DUAL``,
``STATISTICAL_BOUND``, ``EMPIRICAL_CHECK``, ``FALSIFIED``, ``UNVERIFIED`` —
name the strongest guarantee the run actually established; this verifier
issues at most ``STATISTICAL_BOUND`` (it records analytical certificates but
cannot confirm them), and a non-qualified verdict is never a tier.

Artifacts follow the Experiment Artifact Standard (E15C-07): strict RFC 8259
JSON — ``NaN``/``Infinity`` never leave the writer and are refused by the
reader — an unmeasured statistic is ``null`` paired with a status, and the
document declares its ``schemaVersion`` and validates against
``statistical-verification-1.1.json`` before it is written. The writer reuses
the sealed-run canonicalization (``canonical_json``), so artifact digests are
byte-stable the same way sealed runs are. ``read_verification_artifact``
still reads 1.0 artifacts written before the contract landed.

Every random choice comes from ``options.seed``, and the drawn unit cube's
digest is recorded, so one verification run reproduces exactly and a reader
can tell whose samples are whose. Sampling uses the E16-02 kernel through the
same IR-law mapping the SAA solver uses; independence here is statistical —
its own seed, its own cube, its own stream — not a promise about source code,
and E16C-05 grades it: the cube's *provenance* (IID, randomized QMC,
deterministic QMC, Latin hypercube) decides which statistics may carry an
interval at all — an IID-only bound over a non-i.i.d. batch is withheld and
downgraded to a measurement, a randomized-QMC expectation is certified from
independently scrambled replicates instead, and a verifier seed colliding
with the solver's recorded optimization seed caps the verdict at
``inconclusive``.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .errors import InvalidProblemError
from .expressions import EvaluationError
from .problem import OptimizationProblem, schema_errors, tolerance_scale
from .uncertainty import UncertainProblem, UncertaintySet, validate_uncertain_problem
from .verification.artifact import canonical_json, file_digest

VERIFICATION_SCHEMA_VERSION = "1.1"
VERIFICATION_SCHEMA = "statistical-verification-1.1.json"
VERIFICATION_FORMAT = "orbitopt-statistical-verification-1.1"
LEGACY_VERIFICATION_SCHEMAS = {"1.0": "statistical-verification-1.0.json"}
"""Artifacts written before the fail-closed contract landed stay readable; they carry no contract
block, so the runtime contract assertions run only on 1.1 documents."""

VERIFICATION_VERDICTS = ("qualified", "falsified", "rejected", "inconclusive", "not_assessed")
VERIFICATION_TIERS = ("numerical_falsification", "statistical_certificate", "analytical_certificate", "run_record")
VERIFICATION_STATUSES = ("ok", "falsified", "rejected", "inconclusive", "not_run", "undefined", "recorded")
"""Check statuses: the E15C-07 pairings (``ok``/``not_run``/``undefined``) plus the three verdict
statuses a check can earn and ``recorded`` for an analytical certificate this verifier stores but
cannot test."""

CERTIFICATE_TIERS = ("ANALYTICAL_DUAL", "STATISTICAL_BOUND", "EMPIRICAL_CHECK", "FALSIFIED", "UNVERIFIED")
"""Artifact-level tiers, strongest first: a dual/KKT certificate this verifier did not and cannot
confirm; a pass standing on finite-sample bounds; a pass standing only on executed falsification
searches and run records; a refuted design; no standing at all."""

CONTRACT_STATUSES = ("satisfied", "incomplete", "refuted", "not_assessed")
"""``satisfied`` exactly on ``qualified``; ``refuted`` on ``falsified``/``rejected``;
``incomplete`` when ``inconclusive``; ``not_assessed`` when nothing gradeable ran."""

DEFAULT_SAMPLES = 512
DEFAULT_BOOTSTRAP_REPLICATES = 2000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_TRACES_MAX = 8
DEFAULT_ADVERSARIAL_SAMPLES = 32
DEFAULT_CVAR_ALPHA = 0.95


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _strict(value: Any) -> Any:
    """A JSON-safe copy: a non-finite float becomes ``None``, a tuple becomes a list."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _strict(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_strict(v) for v in value]
    return value


@dataclass(frozen=True)
class StatisticalOptions:
    """What one independent audit spends and how it reads the evidence.

    ``method`` is an E16-02 cube method and ``scramble`` selects the Sobol
    variant; together they fix the sample's *provenance*
    (:func:`orbitopt.uncertainty.provenance_of`), and every bound the audit
    issues is gated on it (E16C-05): plain Monte Carlo keeps the sample iid,
    which is the assumption every exact interval here states, while a Sobol
    or Latin-hypercube batch can carry at most a point estimate — unless
    ``rqmc_replicates`` asks for a randomized-QMC estimate, drawing that many
    independently scrambled replicates (distinct seeds, method ``"sobol"``
    with ``scramble=True``) and estimating the expectation's interval from the
    spread across them. ``value_range`` is a declared almost-sure bound on the
    objective's minimisation value: with it the mean's Hoeffding interval is
    valid, without it that field is ``null``/``undefined``. ``cvar_alpha``
    asks for a CVaR certificate even when the problem scores its objective
    another way.
    """

    n_samples: int = DEFAULT_SAMPLES
    method: str = "monte-carlo"
    seed: int = 20261201
    confidence: float = DEFAULT_CONFIDENCE
    bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES
    cvar_alpha: float | None = None
    value_range: tuple[float, float] | None = None
    adversarial_samples: int = DEFAULT_ADVERSARIAL_SAMPLES
    traces_max: int = DEFAULT_TRACES_MAX
    scramble: bool = True
    rqmc_replicates: int = 0

    @property
    def provenance(self) -> str:
        """What the drawn batch is (E16C-05): derived, never self-declared."""
        from orbitopt.uncertainty import provenance_of

        return provenance_of(self.method, self.scramble)

    def replicate_seeds(self) -> tuple[int, ...]:
        """The seeds the audit draws on: ``seed``, then one per requested RQMC replicate."""
        if not self.rqmc_replicates:
            return (int(self.seed),)
        return tuple(int(self.seed) + 104729 * r for r in range(self.rqmc_replicates))

    def __post_init__(self):
        if self.n_samples < 4:
            raise ValueError(f"n_samples must be at least 4, got {self.n_samples}")
        if self.method not in ("monte-carlo", "latin-hypercube", "sobol"):
            raise ValueError(f"unknown sampling method {self.method!r}")
        if not self.scramble and self.method != "sobol":
            raise ValueError(f"scramble=False only describes the sobol method, not {self.method!r}")
        if self.rqmc_replicates < 0 or self.rqmc_replicates == 1:
            raise ValueError("rqmc_replicates must be 0 or at least 2: one replicate has no spread to measure, "
                             f"and {self.rqmc_replicates} is not a replicate count")
        if self.rqmc_replicates and self.provenance != "RANDOMIZED_QMC":
            raise ValueError(f"rqmc_replicates asks for randomized-QMC replicate error estimation, but "
                             f"method={self.method!r}, scramble={self.scramble} is provenance "
                             f"{self.provenance!r}, which has no scramble to randomize over")
        if not 0.5 <= self.confidence < 1.0:
            raise ValueError(f"confidence must lie in [0.5, 1), got {self.confidence}")
        if self.bootstrap_replicates < 2:
            raise ValueError(f"bootstrap_replicates must be at least 2, got {self.bootstrap_replicates}")
        if self.cvar_alpha is not None and not 0.0 < self.cvar_alpha < 1.0:
            raise ValueError(f"cvar_alpha must lie in (0, 1), got {self.cvar_alpha}")
        if self.value_range is not None and not (self.value_range[0] < self.value_range[1]):
            raise ValueError(f"value_range must be an increasing pair, got {self.value_range!r}")
        if self.adversarial_samples < 1 or self.traces_max < 1:
            raise ValueError("adversarial_samples and traces_max must be positive")


@dataclass(frozen=True)
class SolutionClaims:
    """What the solver asserted about its own answer, as far as it is recorded.

    Every field is optional: an absent claim is not checked and never
    fabricated. Objective numbers are in minimisation sense.     ``worst_case`` is
    keyed ``"objective/<name>"`` (the claimed worst value) or
    ``"constraint/<name>"`` (the claimed worst canonical residual, positive
    when violated), the item keys the robust counterpart uses; ``scenarios``
    holds, under the same keys, the ``xi`` at which each worst case is
    claimed to occur. ``dro`` carries, under the same item keys, the value a
    DRO run claims for its ``dro_expectation`` item (objective values in
    minimisation sense, constraint residuals canonical). ``analytical``
    carries whatever certificate the solver produced; it is recorded in the
    artifact with tier ``analytical_certificate`` and is never the basis of a
    verdict.
    """

    expected_objective: float | None = None
    in_sample_objective: float | None = None
    cvar: float | None = None
    value_at_risk: float | None = None
    worst_case: Mapping[str, float] = field(default_factory=dict)
    scenarios: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    violation_probability: Mapping[str, float] = field(default_factory=dict)
    dro: Mapping[str, float] = field(default_factory=dict)
    analytical: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateSolution:
    """The audited design, the claims its producer made about it, and how the producing run stopped.

    ``termination`` is ``None`` for a bare design with no run behind it, which
    is graded against the problem alone. A candidate read from a solver result
    always carries one (``"unknown"`` when the result records none), and then
    the run is graded too: it must have converged, and it must claim the
    statistic its objective is scored by. ``solver_seeds`` are the sample
    seeds the producing run records (E16C-05): the verifier draws its own
    cube, and a verifier seed that collides with the solver's own optimization
    seed would reuse the fit sample as the test sample, so the audit is graded
    on separation instead of trusting it.
    """

    x: Mapping[str, float]
    solver_id: str = "unknown"
    claims: SolutionClaims = field(default_factory=SolutionClaims)
    termination: str | None = None
    solver_seeds: tuple[int, ...] = ()


def candidate_from_result(result: Any, uncertain_problem: UncertainProblem) -> CandidateSolution:
    """A candidate read off a solver result, object or ``to_dict`` form, by field name, never by solver class.

    Worst-case claims come from where a robust result keeps them: every
    scenario an evidence item records under ``data["scenarios"]`` claims that
    the item's reported value (``objective_values`` in declared sense,
    ``constraint_residuals`` canonical) is its worst case over the set, at
    that ``xi``; a ``worst_case_objective`` field claims the objective's worst
    value with no scenario. A reported value with no recorded scenario is a
    nominal reading, not a worst-case claim. A ``dro_expectation`` item's
    claim is read the same way it is written: a ``worst_case_objective``
    field under that operator, a ``dro_expectation`` constraint's reported
    residual (DRO results keep the worst over the ambiguity set there), and a
    DRO item certificate's ``data["items"][name]["worst_value"]`` — all land
    in ``claims.dro``, never in ``claims.worst_case``, so one number never
    speaks for two different statistics. The statistical fields
    (``expected_objective``, ``in_sample_objective``, ``cvar``, ``var``) are
    read as stated, ``optimality_certificate`` evidence is kept as an
    analytical claim, and ``termination`` is kept so the verifier can grade
    the run. The seeds a run records for its own optimization sampling
    (E16C-05) are kept as ``solver_seeds``, so the audit can prove it did not
    reuse them.
    """

    def read(source: Any, name: str, default: Any = None) -> Any:
        if isinstance(source, Mapping):
            return source.get(name, default)
        return getattr(source, name, default)

    inner = uncertain_problem.problem
    objective = inner.objectives[0]
    sign = -1.0 if objective.sense == "maximize" else 1.0
    inequalities = {c.name for c in inner.constraints if c.sense != "=="}
    objective_values = read(result, "objective_values") or {}
    residuals = read(result, "constraint_residuals") or {}
    worst_case: dict[str, float] = {}
    scenarios: dict[str, dict[str, float]] = {}
    dro: dict[str, float] = {}
    analytical: dict[str, Any] = {}
    solver_seeds: set[int] = set()
    top_seed = read(result, "seed")
    if isinstance(top_seed, int) and not isinstance(top_seed, bool):
        solver_seeds.add(int(top_seed))
    evidence = read(result, "evidence") or ()
    for item in (evidence,) if isinstance(evidence, Mapping) or hasattr(evidence, "kind") else evidence:
        data = read(item, "data")
        if not isinstance(data, Mapping):
            continue
        if read(item, "kind") == "optimality_certificate":
            analytical["optimality_certificate"] = dict(data)
        entries = data.get("items")
        if isinstance(entries, Mapping):
            for name, entry in entries.items():
                if isinstance(entry, Mapping) and _number(entry.get("worst_value")):
                    if name == objective.name:
                        dro.setdefault(f"objective/{name}", sign * float(entry["worst_value"]))
                    elif name in inequalities:
                        dro.setdefault(f"constraint/{name}", float(entry["worst_value"]))
        recorded = data.get("seed")
        if isinstance(recorded, int) and not isinstance(recorded, bool):
            solver_seeds.add(int(recorded))
        for key, xi in (data.get("scenarios") or {}).items():
            kind, _, name = str(key).partition("/")
            if kind == "objective" and name == objective.name and _number(objective_values.get(name)):
                worst_case[key] = sign * float(objective_values[name])
            elif kind == "constraint" and name in inequalities and _number(residuals.get(name)):
                worst_case[key] = float(residuals[name])
            else:
                continue
            scenarios[key] = {str(axis): float(v) for axis, v in dict(xi).items()}
    operator = uncertain_problem.operator_for("objective", objective.name)
    worst_objective = _number_or_none(read(result, "worst_case_objective"))
    if worst_objective is not None and operator is not None and operator.operator == "worst_case":
        worst_case.setdefault(f"objective/{objective.name}", sign * worst_objective)
    if worst_objective is not None and operator is not None and operator.operator == "dro_expectation":
        dro.setdefault(f"objective/{objective.name}", sign * worst_objective)
    for constraint in inner.constraints:
        constraint_operator = uncertain_problem.operator_for("constraint", constraint.name)
        if (constraint_operator is not None and constraint_operator.operator == "dro_expectation"
                and _number(residuals.get(constraint.name))):
            dro.setdefault(f"constraint/{constraint.name}", float(residuals[constraint.name]))
    termination = read(result, "termination")
    claims = SolutionClaims(expected_objective=_number_or_none(read(result, "expected_objective")),
                            in_sample_objective=_number_or_none(read(result, "in_sample_objective")),
                            cvar=_number_or_none(read(result, "cvar")),
                            value_at_risk=_number_or_none(read(result, "var")),
                            worst_case=worst_case, scenarios=scenarios, dro=dro, analytical=analytical)
    return CandidateSolution(x=dict(read(result, "x") or {}), solver_id=str(read(result, "solver_id") or "unknown"),
                             claims=claims,
                             termination=str(getattr(termination, "value", termination) or "unknown"),
                             solver_seeds=tuple(sorted(solver_seeds)))


_CLAIM_FIELDS = tuple(SolutionClaims.__dataclass_fields__.values())


def _number_or_none(value: Any) -> float | None:
    return float(value) if _number(value) else None


@dataclass(frozen=True)
class FalsificationTrace:
    """One scenario under which the solution demonstrably fails, and where it came from."""

    source: str
    draw: int | None
    xi: Mapping[str, float]
    residuals: Mapping[str, float]
    violation: float
    objective: float | None
    note: str

    def to_dict(self) -> dict:
        return _strict({"source": self.source, "draw": self.draw, "xi": dict(self.xi),
                        "residuals": dict(self.residuals), "violation": self.violation,
                        "objective": self.objective, "note": self.note})


@dataclass(frozen=True)
class StatisticalVerificationReport:
    """The audit's answer: one verdict, one record per check, the traces, the certificates."""

    status: str
    problem_digest: str
    digest: str
    solver_id: str
    x: Mapping[str, float]
    options: dict[str, Any]
    sampling: dict[str, Any]
    checks: tuple[dict[str, Any], ...]
    certificates: dict[str, Any]
    traces: tuple[FalsificationTrace, ...]
    findings: tuple[dict[str, str], ...]
    claims: dict[str, Any]
    wall_time_s: float
    certificate_tier: str = "UNVERIFIED"
    contract: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """The strict-JSON artifact document: sorted-key ready, every ``null`` carries its status."""
        return _strict({
            "schemaVersion": VERIFICATION_SCHEMA_VERSION, "format": VERIFICATION_FORMAT,
            "status": self.status, "certificate_tier": self.certificate_tier, "contract": self.contract,
            "problem_digest": self.problem_digest, "digest": self.digest,
            "solver_id": self.solver_id, "x": dict(self.x), "options": self.options,
            "sampling": self.sampling, "checks": [dict(c) for c in self.checks],
            "certificates": self.certificates,
            "falsification_traces": [t.to_dict() for t in self.traces], "findings": [dict(f) for f in self.findings],
            "claims_recorded": self.claims, "wall_time_s": self.wall_time_s})

    def write_artifact(self, path: str | Path) -> str:
        """Validate, refuse any non-finite value, write canonical strict JSON; return the file digest."""
        document = self.to_dict()
        errors = schema_errors(document, VERIFICATION_SCHEMA)
        contract_errors = verification_contract_errors(document)
        if errors or contract_errors:
            raise ValueError(f"artifact violates {VERIFICATION_SCHEMA}: "
                             + "; ".join([f"{e.path}: {e.message}" for e in errors]
                                         + [f"{e['field']}: {e['message']}" for e in contract_errors]))
        data = canonical_json(document)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return file_digest(data)


def verification_contract_errors(document: Mapping[str, Any]) -> list[dict[str, str]]:
    """The runtime face of the fail-closed contract, asserted on every written and read 1.1 artifact.

    Schema validation says the document is well formed; these assertions say a pass is
    *admissible*: ``qualified`` requires a certifying tier, a satisfied contract, no gaps and at
    least one executed check; a refutation requires the ``FALSIFIED`` tier and the evidence it
    rests on; anything else must state that it verifies nothing.
    """
    errors: list[dict[str, str]] = []
    status = document.get("status")
    if status not in VERIFICATION_VERDICTS:
        return [{"field": "status", "message": f"unknown verdict {status!r}"}]
    tier = document.get("certificate_tier")
    if tier not in CERTIFICATE_TIERS:
        errors.append({"field": "certificate_tier", "message": f"unknown certificate tier {tier!r}"})
    contract = document.get("contract")
    if not isinstance(contract, Mapping):
        errors.append({"field": "contract", "message": "the contract block is missing"})
        contract = {}
    gaps = contract.get("gaps") or []
    if status == "qualified":
        if tier not in ("STATISTICAL_BOUND", "EMPIRICAL_CHECK"):
            errors.append({"field": "certificate_tier",
                           "message": f"a pass at tier {tier!r} is inadmissible: a qualified verdict needs "
                                      "executed statistical or falsification evidence"})
        if contract.get("status") != "satisfied":
            errors.append({"field": "contract.status",
                           "message": "a passing artifact must carry a satisfied contract"})
        if gaps:
            errors.append({"field": "contract.gaps",
                           "message": "a passing artifact cannot carry a contract gap"})
        checks = document.get("checks") or ()
        if not any(c.get("status") == "ok" and c.get("tier") in ("statistical_certificate",
                                                                 "numerical_falsification", "run_record")
                   and _is_evidence(c) for c in checks):
            errors.append({"field": "checks",
                           "message": "a passing artifact states no executed check: a verdict with nothing "
                                     "behind it is not a pass"})
        refuted = [c.get("id") for c in checks if c.get("status") in ("falsified", "rejected", "inconclusive")]
        if refuted:
            errors.append({"field": "checks",
                           "message": f"a passing artifact carries decisive checks {refuted}: a check that "
                                      "refutes or cannot decide caps the verdict below qualified"})
    elif status in ("falsified", "rejected"):
        if tier != "FALSIFIED":
            errors.append({"field": "certificate_tier",
                           "message": f"a refuting verdict carries tier {tier!r}, not FALSIFIED"})
        if contract.get("status") != "refuted":
            errors.append({"field": "contract.status",
                           "message": "a refuting artifact must carry a refuted contract"})
        if status == "falsified" and not document.get("falsification_traces"):
            errors.append({"field": "falsification_traces",
                           "message": "a falsification without a trace is a guess"})
    else:
        if tier != "UNVERIFIED":
            errors.append({"field": "certificate_tier",
                           "message": f"tier {tier!r} asserts standing a {status} verdict does not have"})
        if contract.get("status") not in CONTRACT_STATUSES or contract.get("status") == "satisfied":
            errors.append({"field": "contract.status",
                           "message": f"a {status} artifact must state an honest contract status"})
    return errors


def _is_evidence(check: Mapping[str, Any]) -> bool:
    """Whether a check can stand behind a pass: a ``coverage:`` check only names the routine an operator
    has, so it can refuse an operator but is never evidence about the design."""
    return not str(check.get("id", "")).startswith("coverage:")


def read_verification_artifact(path: str | Path) -> dict:
    """Load a written artifact: a bare ``NaN``/``Infinity`` token or a schema violation raises ``ValueError``.

    Artifacts written under 1.0 are read against the 1.0 schema; the contract assertions run on
    the current format, where a document that could not have been written is refused as if it had.
    """
    text = Path(path).read_text(encoding="utf-8")

    def reject(token: str) -> Any:
        raise ValueError(f"strict JSON refuses the token {token!r}")

    document = json.loads(text, parse_constant=reject)
    version = str(document.get("schemaVersion", VERIFICATION_SCHEMA_VERSION))
    schema = VERIFICATION_SCHEMA if version == VERIFICATION_SCHEMA_VERSION \
        else LEGACY_VERIFICATION_SCHEMAS.get(version, VERIFICATION_SCHEMA)
    errors = schema_errors(document, schema)
    contract_errors = verification_contract_errors(document) if schema == VERIFICATION_SCHEMA else []
    if errors or contract_errors:
        raise ValueError(f"artifact violates {schema}: "
                         + "; ".join([f"{e.path}: {e.message}" for e in errors]
                                     + [f"{e['field']}: {e['message']}" for e in contract_errors]))
    return document


class _Law:
    """The declared laws, sampled through the E16-02 kernel from this verifier's own seed.

    The IR law -> kernel variable mapping mirrors ``solvers/saa.py``: every
    axis becomes a random variable stated in the unit the embedded parameter
    declares, and the one IR kind the kernel lacks, ``exponential``, is
    inverted from the same uniforms. A parameter the uncertainty section names
    without a law — legal under a pure ``worst_case`` contract — simply has no
    column in the sample.
    """

    def __init__(self, wrapper: UncertainProblem):
        from orbitopt.uncertainty import (Empirical, LogNormal, Normal, RandomVariable, TruncatedNormal, Uniform,
                                          UncertaintyError, UncertaintyRegistry)

        self.names: list[str] = []
        self.exponential: dict[str, float] = {}
        parameters = {p.name: p for p in wrapper.problem.parameters}
        registry = UncertaintyRegistry()
        for item in wrapper.uncertainty.parameters:
            parameter = parameters.get(item.name)
            if parameter is None:
                raise UncertaintyError(f"uncertain parameter {item.name!r} is not a parameter of the problem")
            law = item.distribution
            if law is None:
                continue
            if law.kind == "exponential":
                self.exponential[item.name] = float(law.rate)
                self.names.append(item.name)
                continue
            if law.kind == "uniform":
                distribution = Uniform(lower=law.lower, upper=law.upper)
            elif law.kind == "normal":
                distribution = Normal(mu=law.mean, sigma=law.sd)
            elif law.kind == "truncated-normal":
                distribution = TruncatedNormal(mu=law.mean, sigma=law.sd, lower=law.lower, upper=law.upper)
            elif law.kind == "lognormal":
                distribution = LogNormal(mu=math.log(law.median), sigma=law.sigma_log)
            elif law.kind == "empirical":
                distribution = Empirical(values=law.samples, weights=law.weights)
            else:
                raise UncertaintyError(f"law kind {law.kind!r} is not one the verifier can sample")
            registry.register_variable(RandomVariable(name=item.name, unit=parameter.unit,
                                                     distribution=distribution))
            self.names.append(item.name)
        self.registry = registry
        self.dims = len(self.names)
        self.lawless = [p.name for p in wrapper.uncertainty.parameters if p.name not in set(self.names)]

    def draw(self, seed: int, n: int, method: str, scramble: bool = True) -> Any:
        """``n`` rows of declared-unit xi in :attr:`names` order, from an independent cube.

        ``scramble`` selects the Sobol provenance (E16C-05); it is inert for
        the other methods, whose cubes carry their own.
        """
        import numpy as np

        from orbitopt.uncertainty import unit_cube

        u = unit_cube(int(n), self.dims, int(seed), method, scramble)
        if not self.exponential:
            return self.registry.sample_uniforms(self.names, u), u
        columns = []
        for i, name in enumerate(self.names):
            rate = self.exponential.get(name)
            columns.append(-np.log1p(-u[:, i]) / rate if rate is not None
                           else self.registry.sample_uniforms([name], u[:, i:i + 1])[:, 0])
        return np.column_stack(columns), u


def _variants(inner: OptimizationProblem, names: Sequence[str], rows: Any) -> tuple[OptimizationProblem, ...]:
    from dataclasses import replace

    out = []
    for row in rows:
        values = dict(zip(names, (float(v) for v in row)))
        parameters = tuple(replace(p, value=values[p.name]) if p.name in values else p
                           for p in inner.parameters)
        out.append(replace(inner, parameters=parameters))
    return tuple(out)


def _sanitized_claims(candidate: CandidateSolution) -> tuple[CandidateSolution, list[str]]:
    """Strip non-finite or malformed claim values, naming everything dropped.

    Claims are external input: a corrupted value must neither crash the audit nor silently
    take part in a check. Each dropped value becomes a ``claims_corrupted`` contract gap, so
    a ``NaN`` claim can only pull the verdict down, never lift it.
    """
    from dataclasses import replace

    claims = candidate.claims if isinstance(candidate.claims, SolutionClaims) \
        else SolutionClaims(**dict(candidate.claims or {}))
    corrupted: list[str] = []

    def one(value: Any, name: str) -> float | None:
        if value is None:
            return None
        if _number(value):
            return float(value)
        corrupted.append(name)
        return None

    def table(values: Any, name: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, value in (values or {}).items():
            if _number(value):
                out[str(key)] = float(value)
            else:
                corrupted.append(f"{name}/{key}")
        return out

    scenarios: dict[str, dict[str, float]] = {}
    for key, point in (claims.scenarios or {}).items():
        if not isinstance(point, Mapping):
            corrupted.append(f"scenarios/{key}")
            scenarios[str(key)] = {}
            continue
        clean_point: dict[str, float] = {}
        for axis, value in point.items():
            if _number(value):
                clean_point[str(axis)] = float(value)
            else:
                corrupted.append(f"scenarios/{key}/{axis}")
        scenarios[str(key)] = clean_point
    clean = replace(claims, expected_objective=one(claims.expected_objective, "expected_objective"),
                    in_sample_objective=one(claims.in_sample_objective, "in_sample_objective"),
                    cvar=one(claims.cvar, "cvar"),
                    value_at_risk=one(claims.value_at_risk, "value_at_risk"),
                    worst_case=table(claims.worst_case, "worst_case"),
                    dro=table(claims.dro, "dro"),
                    violation_probability=table(claims.violation_probability, "violation_probability"),
                    scenarios=scenarios)
    return replace(candidate, claims=clean), corrupted


class _Audit:
    """One audit's mutable interior: the drawn scores and everything computed from them."""

    def __init__(self, wrapper: UncertainProblem, candidate: CandidateSolution, options: StatisticalOptions,
                 tools: Mapping[str, Callable[..., Any]] | None):
        candidate, corrupted = _sanitized_claims(candidate)
        self.up, self.candidate, self.options, self.tools = wrapper, candidate, options, tools
        self.inner = wrapper.problem
        self.objective = self.inner.objectives[0]
        self.sign = -1.0 if self.objective.sense == "maximize" else 1.0
        self.tol = self.inner.verification.constraint_tol
        self.evaluations = 0
        self.failures = 0
        self.nominal_only = False
        self.checks: list[dict[str, Any]] = []
        self.certificates: dict[str, Any] = {}
        self.traces: list[FalsificationTrace] = []
        self.findings: list[dict[str, str]] = []
        self.gaps: list[dict[str, str]] = []
        self.corrupted_claims: list[str] = corrupted
        self.needs_law = False
        self.cube_drawn = False
        self.drawn: list[dict[str, float]] = []
        self.values: list[float] = []
        self.replicate_values: list[list[float]] = []
        self.margin: dict[str, list[float]] = {c.name: [] for c in self.inner.constraints}
        self.violates: list[bool] = []
        self.feasible_draws = 0
        self.xi_names = list(wrapper.xi_names)
        self.missing_claims: list[str] = []

    def add_check(self, check_id: str, tier: str, target: str, status: str, **numbers: Any) -> dict[str, Any]:
        check = {"id": check_id, "tier": tier, "target": target, "status": status, **_strict(numbers)}
        self.checks.append(check)
        return check

    def finding(self, code: str, message: str) -> None:
        self.findings.append({"code": code, "message": message})

    def gap(self, code: str, message: str, target: str | None = None) -> None:
        """One reason this audit cannot certify: fail-closed, it only ever pulls a verdict down."""
        entry = {"code": code, "message": message}
        if target is not None:
            entry["target"] = target
        self.gaps.append(entry)

    def trace(self, source: str, draw: int | None, xi: Mapping[str, float], residuals: Mapping[str, float],
              violation: float, objective: float | None, note: str) -> None:
        if len(self.traces) < self.options.traces_max:
            self.traces.append(FalsificationTrace(source, draw, dict(xi), dict(residuals), violation, objective,
                                                  note))

    def sample_scores(self, law: _Law, seeds: Sequence[int] | None = None) -> None:
        """Score every drawn scenario once through ``evaluate``: values in minimisation sense, margins per constraint.

        One batch per seed is drawn and kept as a replicate (E16C-05): a
        randomized-QMC audit asks for one batch per scramble seed so the
        spread across replicates can carry the expectation's interval, while
        every other provenance draws the single batch its point estimates come
        from. Falsification still sees every drawn scenario of every batch.
        """
        cubes = []
        for seed in (seeds if seeds is not None else (self.options.seed,)):
            rows, cube = law.draw(seed, self.options.n_samples, self.options.method, self.options.scramble)
            cubes.append(cube)
            batch: list[float] = []
            for row, variant in zip(rows, _variants(self.inner, law.names, rows)):
                i = len(self.drawn)
                xi = {name: float(row[j]) for j, name in enumerate(law.names)}
                self.drawn.append(xi)
                try:
                    ev = variant.evaluate(self.candidate.x, self.tools)
                    residuals = {name: float(ev.residuals[name]) for name in self.margin}
                    value = self.sign * float(ev.objectives[self.objective.name])
                except (EvaluationError, KeyError, TypeError, ValueError):
                    self.failures += 1
                    self.violates.append(True)
                    for column in self.margin.values():
                        column.append(math.inf)
                    self.trace("evaluation-failed", i, xi, {}, math.inf, None,
                               "the reference simulator raised for this scenario; counted as a violation")
                    continue
                if not math.isfinite(value) or not all(math.isfinite(m) for m in residuals.values()):
                    self.failures += 1
                    self.violates.append(True)
                    for column in self.margin.values():
                        column.append(math.inf)
                    self.trace("evaluation-failed", i, xi, {}, math.inf, None,
                               "the reference simulator returned a non-finite reading for this scenario; a "
                               "reading that is not a number is a scenario the design fails, not a gap in "
                               "the evidence")
                    continue
                self.evaluations += 1
                self.values.append(value)
                batch.append(value)
                violated = False
                for c in self.inner.constraints:
                    margin = c.violation(residuals[c.name]) / _scale(c, self.tol)
                    self.margin[c.name].append(margin)
                    violated = violated or margin > 1.0
                self.violates.append(violated)
                self.feasible_draws += int(not violated)
            self.replicate_values.append(batch)
        self.cube_digest = "sha256:" + hashlib.sha256(
            b"".join(cube.astype(">f8").tobytes() for cube in cubes)).hexdigest()

    def xi_at(self, i: int) -> dict[str, float]:
        return dict(self.drawn[i]) if i < len(self.drawn) else {}


@dataclass(frozen=True)
class _CP:
    """A Clopper-Pearson interval on a binomial proportion."""

    k: int
    n: int
    lower: float
    upper: float


def _clopper_pearson(k: int, n: int, confidence: float) -> _CP:
    from scipy.stats import beta

    alpha = 1.0 - confidence
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return _CP(k, n, lower, upper)


def _cp_one_sided(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact one-sided Clopper-Pearson bounds for ``k`` successes in ``n`` Bernoulli draws."""
    from scipy.stats import beta

    k = int(k)
    n = int(n)
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    k = max(0, min(n, k))
    lower = 0.0 if k == 0 else min(1.0, max(0.0, float(beta.ppf(1.0 - confidence, k, n - k + 1))))
    upper = 1.0 if k == n else min(1.0, max(0.0, float(beta.ppf(confidence, k + 1, n - k))))
    return lower, upper


def _joint_bonferroni_certificate(audit: _Audit, confidence: float) -> dict[str, Any]:
    """A conservative joint-feasibility bound from per-constraint one-sided violation bounds."""
    rows: list[tuple[str, int, int]] = []
    for c in audit.inner.constraints:
        column = audit.margin.get(c.name) or []
        if not column:
            continue
        k = sum(1 for margin in column if not math.isfinite(margin) or margin > 1.0)
        rows.append((c.name, k, len(column)))
    if not rows:
        return {"status": "undefined", "constraints": 0, "confidence_level": confidence,
                "detail": "no constraint column was sampled, so no union-bound certificate is available"}
    individual_confidence = 1.0 - (1.0 - confidence) / len(rows)
    individual: dict[str, dict[str, Any]] = {}
    joint_upper = 0.0
    for name, k, n in rows:
        _, upper = _cp_one_sided(k, n, individual_confidence)
        individual[name] = {"empirical_rate": k / n, "certified_violation_upper_bound": upper,
                           "confidence_level": individual_confidence, "sample_size": n, "n": n}
        joint_upper = min(1.0, joint_upper + upper)
    return {"status": "ok", "confidence_level": confidence, "confidence": confidence,
            "individual_confidence_level": individual_confidence, "constraints": len(rows),
            "individual": individual,
            "individual_certified_violation_upper_bounds": {
                name: bound["certified_violation_upper_bound"] for name, bound in individual.items()},
            "certified_joint_violation_upper_bound": joint_upper,
            "certified_joint_satisfaction_lower_bound": max(0.0, 1.0 - joint_upper),
            "method": "Bonferroni union bound over exact Clopper-Pearson one-sided upper bounds, each at "
                      f"confidence {individual_confidence:.6g}"}


def _t_interval(values: Sequence[float], confidence: float) -> tuple[float, float, float]:
    """The mean and its two-sided Student-t interval; degenerate to the point for one value."""
    import numpy as np
    from scipy.stats import t

    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return mean, mean, mean
    sd = float(np.std(values, ddof=1))
    margin = float(t.ppf((1.0 + confidence) / 2.0, n - 1)) * sd / math.sqrt(n)
    return mean, mean - margin, mean + margin


def _bootstrap_interval(values: Sequence[float], statistic: Callable[[Any], float], confidence: float,
                        replicates: int, seed: int) -> tuple[float, float] | None:
    """A percentile bootstrap interval for ``statistic`` of a resample; ``None`` when the sample is empty."""
    import numpy as np

    data = np.asarray(values, dtype=float)
    if data.size == 0 or not np.all(np.isfinite(data)):
        return None
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, data.size, size=(int(replicates), data.size))
    draws = np.array([statistic(data[row]) for row in indices], dtype=float)
    draws = draws[np.isfinite(draws)]
    if draws.size < 2:
        return None
    lo, hi = (1.0 - confidence) / 2.0, 1.0 - (1.0 - confidence) / 2.0
    return float(np.quantile(draws, lo)), float(np.quantile(draws, hi))


def _hoeffding_interval(values: Sequence[float], confidence: float,
                        value_range: tuple[float, float] | None) -> tuple[float, float] | None:
    if value_range is None or not values:
        return None
    a, b = value_range
    half = (b - a) * math.sqrt(math.log(2.0 / (1.0 - confidence)) / (2.0 * len(values)))
    mean = sum(values) / len(values)
    return mean - half, mean + half


def _tail_mean(values: Any, alpha: float) -> float:
    """The mean of the worst ``1 - alpha`` fraction, minimisation sense: the CVaR plug-in."""
    import numpy as np

    if values.size == 0:
        return math.nan
    ordered = np.sort(values)[::-1]
    count = max(1, math.ceil((1.0 - alpha) * values.size))
    return float(np.mean(ordered[:count]))


def _kernel_set_of(up: UncertainProblem, ir_set: UncertaintySet) -> tuple[Any, list[float], list[float]]:
    """``(kernel set, declared centres, declared per-axis deviations)`` for an IR set.

    The construction mirrors ``optimization/robust.py``'s counterpart kernel:
    an interval is a budgeted box, an ellipsoid or l2 ball is a diagonal-shape
    ellipsoid, an l-inf budget is a budgeted set, an l1 budget is the
    Bertsimas-Sim set itself. Deviations carry each axis' declared unit.
    """
    from orbitopt.uncertainty.sets import BudgetedSet, EllipsoidalSet, UncertaintyError

    nominal = {p.name: float(p.value) for p in up.problem.parameters}
    scales = {p.name: _unit_scale(p.unit) for p in up.problem.parameters}
    names = list(ir_set.names)
    if ir_set.kind == "interval":
        centre = [(float(lo) + float(hi)) / 2.0 for lo, hi in zip(ir_set.lower, ir_set.upper)]
        dev = [(float(hi) - float(lo)) / 2.0 for lo, hi in zip(ir_set.lower, ir_set.upper)]
    else:
        centre = [float(c) if c is not None else float(nominal[n]) for n, c in zip(names, ir_set.center or ())] \
            if ir_set.center is not None else [float(nominal[n]) for n in names]
        weights = list(ir_set.weights) if ir_set.weights is not None else None
        dev = [float(ir_set.radius) * (weights[i] if weights else scales[names[i]]) for i in range(len(names))]
    if ir_set.kind == "interval":
        return BudgetedSet(centre=tuple(centre), radius=tuple(dev), gamma=float(len(names))), centre, dev
    if ir_set.kind == "ellipsoid" or (ir_set.kind == "norm-budget" and ir_set.norm == "l2" and ir_set.gamma is None):
        shape = tuple(tuple(dev[i] * dev[j] if i == j else 0.0 for j in range(len(names)))
                      for i in range(len(names)))
        return EllipsoidalSet(centre=tuple(centre), shape=shape), centre, dev
    if ir_set.kind == "norm-budget" and ir_set.norm in ("linf", "l1"):
        return BudgetedSet(centre=tuple(centre), radius=tuple(dev),
                           gamma=float(ir_set.gamma if ir_set.gamma is not None else len(names))), centre, dev
    raise UncertaintyError(f"uncertainty set {ir_set.name!r} (kind {ir_set.kind!r}) has no verifier adversary")


def _scale(constraint: Any, tol: float) -> float:
    """One allowance of ``constraint``: the unit every violation margin here is counted in."""
    return max(constraint.allowance(tol), tolerance_scale(constraint.rhs) * 1e-12)


def _unit_scale(unit: str) -> float:
    from .units import parse_unit

    return parse_unit(unit).scale


class _Adversary:
    """A pattern-search maximiser over one declared set, using only ``evaluate`` and set membership.

    It starts from the centre, the axis ends, the kernel's support points along
    random directions and set samples, then sweeps coordinate steps that only
    accept feasible improvements. It is a falsifier, not a prover: finding a
    violation settles the matter, failing to find one only bounds what this
    search saw, which the check records as ``search-based`` with the spend.
    """

    def __init__(self, audit: _Audit, ir_set: UncertaintySet):
        self.audit = audit
        self.kernel, self.centre, self.dev = _kernel_set_of(audit.up, ir_set)
        import numpy as np

        self.names = list(ir_set.names)
        self.centre_np = np.asarray(self.centre, dtype=float)
        self.dev_np = np.asarray(self.dev, dtype=float)
        self.evaluations = 0
        self.limit = 4000

    def score(self, xi: Any) -> float:
        """What the adversary maximises: the target's minimisation-sense value or violation margin."""
        return self.scores(xi)[self.target_key]

    def search(self, target: str) -> tuple[float, Any, int]:
        """``(best score, best xi as float list, evaluations spent)`` maximising ``target`` over the set.

        ``target`` is an item key, ``objective/<name>`` or ``constraint/<name>``, as :meth:`scores` reads.
        """
        import numpy as np

        self.target_key = target
        starts = [self.centre_np]
        starts += [self.kernel.worst_case(direction) for direction in self._directions()]
        starts += [np.asarray(row, dtype=float) for row in self.kernel.sample(self.audit.options.adversarial_samples,
                                                                             self.audit.options.seed)]
        best_score, best_xi = -math.inf, None
        try:
            for start in starts:
                xi = np.asarray(start, dtype=float)
                if not self.kernel.contains(xi):
                    continue
                score = self.score(xi)
                if score > best_score:
                    best_score, best_xi = score, xi
                scale = 0.5
                while scale > 1e-4:
                    improved = False
                    for axis in range(self.kernel.dimension):
                        if self.dev_np[axis] == 0.0:
                            continue
                        for sign in (1.0, -1.0):
                            step = xi.copy()
                            step[axis] += sign * scale * self.dev_np[axis]
                            if not self.kernel.contains(step):
                                continue
                            candidate = self.score(step)
                            if candidate > score + 1e-12:
                                score, xi, improved = candidate, step, True
                    if not improved:
                        scale *= 0.5
                if score > best_score:
                    best_score, best_xi = score, xi
        except _AdversaryBudget:
            pass  # the cap stops the search; what it found so far still stands, the spend records the rest
        return best_score, best_xi, self.evaluations

    def _directions(self, count: int = 8) -> list[Any]:
        import numpy as np

        rng = np.random.default_rng(self.audit.options.seed + 31)
        signs = np.sign(rng.standard_normal((count, self.kernel.dimension)))
        return [[float(v) if v != 0.0 else 1.0 for v in row] for row in signs]

    def scores(self, xi: Any) -> dict[str, float]:
        """Every item's reading at one scenario, by item key: the objective's minimisation value, each margin."""
        if self.evaluations >= self.limit:
            raise _AdversaryBudget()
        self.evaluations += 1
        return self.readings(xi)

    def readings(self, xi: Any) -> dict[str, float]:
        """:meth:`scores` outside the search budget: one evaluation at ``xi``, which the caller counts."""
        from dataclasses import replace

        inner = self.audit.inner
        values = dict(zip(self.names, (float(v) for v in xi)))
        variant = replace(inner, parameters=tuple(replace(p, value=values[p.name]) if p.name in values else p
                                                  for p in inner.parameters))
        objective_key = f"objective/{self.audit.objective.name}"
        try:
            ev = variant.evaluate(self.audit.candidate.x, self.audit.tools)
            readings = {objective_key: self.audit.sign * float(ev.objectives[self.audit.objective.name])}
            for c in inner.constraints:
                readings[f"constraint/{c.name}"] = c.violation(float(ev.residuals[c.name])) \
                    / _scale(c, self.audit.tol)
        except (EvaluationError, KeyError, TypeError, ValueError, ArithmeticError):
            return {objective_key: math.inf, **{f"constraint/{c.name}": math.inf for c in inner.constraints}}
        return {key: value if math.isfinite(value) else math.inf for key, value in readings.items()}


class _AdversaryBudget(Exception):
    """The adversarial search stopped at its evaluation cap: what it reports bounds the search, not the set."""


def _objective_operator(up: UncertainProblem) -> Any:
    return up.operator_for("objective", up.problem.objectives[0].name) if isinstance(up.problem.objectives[0].name,
                                                                                      str) else None


def verify_solution(uncertain_problem: UncertainProblem | Mapping[str, Any], solution: CandidateSolution
                    | Mapping[str, Any], *, options: StatisticalOptions | None = None,
                    tools: Mapping[str, Callable[..., Any]] | None = None) -> StatisticalVerificationReport:
    """Audit one solution against its problem's own laws and sets, independently of whoever produced it.

    ``uncertain_problem`` is an :class:`UncertainProblem` or its wrapper
    document; ``solution`` is a :class:`CandidateSolution` or any result that
    ``candidate_from_result`` reads. The audit always runs the reference
    simulator on its own seeded sample; checks the applicable operators —
    hard, expected, chance, CVaR, worst case; and matches the solver's claims
    against the independent numbers. Never raises for a solver-side problem:
    an invalid candidate yields a ``not_assessed`` report with the finding.
    """
    started = time.perf_counter()
    options = options or StatisticalOptions()
    up = uncertain_problem if isinstance(uncertain_problem, UncertainProblem) \
        else UncertainProblem.from_dict(uncertain_problem)
    errors = validate_uncertain_problem(up)
    if errors:
        raise InvalidProblemError(errors)
    try:
        candidate = solution if isinstance(solution, CandidateSolution) else candidate_from_result(solution, up)
    except Exception as exc:  # noqa: BLE001 - a candidate that cannot be read is not_assessed, never a pass
        audit = _Audit(up, CandidateSolution(x={}), options, tools)
        audit.finding("internal_failure", f"the candidate could not be read: {type(exc).__name__}: {exc}")
        audit.gap("internal_failure", "the audit could not read the candidate; nothing was assessed")
        return _finish(audit, "not_assessed", started, {})
    audit = _Audit(up, candidate, options, tools)
    try:
        return _run_audit(audit, started)
    except InvalidProblemError:
        raise
    except Exception as exc:  # noqa: BLE001 - a broken audit reports itself, it never crashes to a pass
        audit.finding("internal_failure", f"the audit itself failed: {type(exc).__name__}: {exc}")
        audit.gap("internal_failure", f"the audit failed mid-flight: {type(exc).__name__}: {exc}")
        return _finish(audit, "not_assessed", started, {})


def _run_audit(audit: _Audit, started: float) -> StatisticalVerificationReport:
    inner = audit.inner
    x = audit.candidate.x
    missing = [v.name for v in inner.variables if v.name not in x or not _number(x[v.name])]
    if missing:
        audit.finding("invalid_candidate", f"the candidate carries no finite value for {missing}")
        return _finish(audit, "not_assessed", started, {})
    out_of_domain = [v.name for v in inner.variables if v.domain_violations(x[v.name], audit.tol)]
    if out_of_domain:
        audit.trace("candidate", None, {}, {}, math.inf, None,
                    f"the design itself lies outside the domain of {out_of_domain}")
        audit.add_check("candidate:domain", "numerical_falsification", "design", "falsified",
                        detail="the design violates its own variable bounds; every scenario inherits this")
        return _finish(audit, "falsified", started, {})

    operators = {"objective": _objective_operator(audit.up)}
    constraint_operators = {c.name: audit.up.operator_for("constraint", c.name) for c in inner.constraints}
    _coverage_checks(audit, operators["objective"], constraint_operators)
    needs_law = _needs_sampling(audit.up, operators["objective"], constraint_operators)
    audit.needs_law = needs_law
    if audit.corrupted_claims:
        audit.finding("claims_corrupted", f"claim values dropped as non-finite or malformed: "
                                         f"{audit.corrupted_claims}")
        audit.gap("claims_corrupted", "the candidate carried claim values that are not finite numbers; they "
                                      "were dropped and the checks that would have tested them cannot run")
    law: _Law | None = None
    if needs_law:
        try:
            law = _Law(audit.up)
        except Exception as exc:  # noqa: BLE001 - an unsamplable law is honest evidence, not a crash
            audit.finding("sampling_unavailable", f"{type(exc).__name__}: {exc}")
            audit.gap("sampling_skipped", f"the contract needs sampling but no cube could be drawn: "
                                          f"{type(exc).__name__}: {exc}")
    if law is not None and law.dims:
        audit.sample_scores(law, audit.options.replicate_seeds())
        audit.cube_drawn = True
    elif needs_law:
        audit.finding("sampling_unavailable", "the uncertainty section names no samplable law; "
                                              "the sampled checks did not run")
        audit.gap("sampling_skipped", "the contract needs sampling but the uncertainty section names no "
                                      "samplable law; the sampled checks did not run")
    sampling = {"n_samples": audit.options.n_samples if (law is not None and law.dims) else 0,
                "method": audit.options.method, "seed": audit.options.seed,
                "provenance": audit.options.provenance,
                "rqmc_replicates": audit.options.rqmc_replicates,
                "replicate_seeds": list(audit.options.replicate_seeds()) if audit.options.rqmc_replicates else None,
                "cube_digest": getattr(audit, "cube_digest", None),
                "cube_status": "ok" if hasattr(audit, "cube_digest") else "not_run",
                "simulator_evaluations": audit.evaluations, "evaluation_failures": audit.failures,
                "independence": "the verifier drew its own cube; no solver sample, surrogate or fit state was read"}
    if law is not None and law.dims:
        _scored_checks(audit, operators["objective"], constraint_operators)
    else:
        _nominal_checks(audit)
    _hard_checks(audit, constraint_operators)
    _worst_case_checks(audit, operators["objective"], constraint_operators)
    _dro_checks(audit, operators["objective"], constraint_operators)
    _dro_scope_checks(audit, operators["objective"], constraint_operators)
    _claim_checks(audit, operators["objective"], sampling)
    _run_checks(audit, operators["objective"])
    _independence_checks(audit)
    _analytical_record(audit)
    audit.gaps = _contract_gaps(audit, operators["objective"], constraint_operators)
    status = _decide(audit)
    return _finish(audit, status, started, sampling)


def _nominal_checks(audit: _Audit) -> None:
    """No sample ran (a pure set or identity contract, or no samplable law): score the design at nominal xi.

    The one nominal scenario is the weakest evidence there is — never a
    certificate — but a design that breaks a hard constraint even at nominal
    is refuted outright, and the sampled certificates are written as
    ``not_run`` with the reason, per the null-plus-status discipline.
    """
    nominal_xi = {}
    for p in audit.up.uncertainty.parameters:
        declared = next((q for q in audit.inner.parameters if q.name == p.name), None)
        if declared is not None:
            nominal_xi[p.name] = float(declared.value)
    try:
        ev = audit.inner.evaluate(audit.candidate.x, audit.tools)
        nominal_value = audit.sign * float(ev.objectives[audit.objective.name])
        residuals = {c.name: float(ev.residuals[c.name]) for c in audit.inner.constraints}
        if not math.isfinite(nominal_value) or not all(math.isfinite(v) for v in residuals.values()):
            raise EvaluationError("the reference simulator returned a non-finite reading")
    except (EvaluationError, KeyError, TypeError, ValueError) as exc:
        audit.failures += 1
        audit.trace("nominal", None, nominal_xi, {}, math.inf, None,
                    f"the reference simulator raised at the nominal scenario: {type(exc).__name__}: {exc}")
        audit.add_check("nominal:evaluation", "numerical_falsification", "design", "falsified",
                        detail="the design cannot even be scored at the nominal scenario")
        nominal_value = None
    else:
        audit.evaluations += 1
        for c in audit.inner.constraints:
            margin = c.violation(residuals[c.name]) / _scale(c, audit.tol)
            audit.margin[c.name].append(margin)
    audit.drawn.append(nominal_xi)
    audit.nominal_only = True
    audit.certificates["feasibility_probability"] = {
        "status": "not_run", "scope": "joint_all_constraints", "empirical_rate": None,
        "certified_lower_bound": None, "confidence_level": audit.options.confidence, "n": 0, "sample_size": 0,
        "detail": "no scenario was sampled: the contract scores by set or identity, so only the nominal and "
                  "adversarial checks ran"}
    audit.certificates["expected_objective"] = {
        "status": "not_run", "nominal_value": nominal_value,
        "detail": "the objective carries no samplable law, so no expectation was estimated; the value at the "
                  "nominal scenario is recorded for reference only"}


def _needs_sampling(up: UncertainProblem, objective_operator: Any, constraint_operators: Mapping[str, Any]) -> bool:
    sampling = {"expectation", "cvar", "mean_variance", "chance", "dro_expectation"}
    if objective_operator is not None and objective_operator.operator in sampling:
        return True
    if any(op is not None and op.operator in sampling for op in constraint_operators.values()):
        return True
    return bool(up.uncertainty.parameters) and objective_operator is None


_INDEPENDENT_ROUTINES = {
    "identity": "the nominal scenario and the domain: an item scored by its value at one scenario is graded there",
    "expectation": "Student-t, bootstrap and Hoeffding intervals on the independent mean",
    "worst_case": "a pattern-search adversary over the declared set, and the recorded scenario re-scored",
    "cvar": "a bootstrap interval on the plug-in tail mean, and the VaR of the same independent sample",
    "mean_variance": "a bootstrap interval on the plug-in mean plus risk aversion times the variance",
    "chance": "a Clopper-Pearson interval on the drawn violation count against the declared epsilon",
    "dro_expectation": "independent adversarial laws over the declared ambiguity set, each scored on the "
                       "verifier's own evaluations",
}
"""The E16 IR risk operators this verifier audits independently, and the routine that does it.
``_coverage_checks`` refuses any declared operator this table does not name: an operator added to
the IR without a verifier routine here fails the audit explicitly instead of passing untested."""


def _coverage_checks(audit: _Audit, objective_operator: Any, constraint_operators: Mapping[str, Any]) -> None:
    """One check per declared item: its risk operator has an independent routine, or the audit refuses."""
    items = {f"objective/{audit.objective.name}": objective_operator,
             **{f"constraint/{c.name}": constraint_operators.get(c.name) for c in audit.inner.constraints}}
    for key in sorted(items):
        operator = items[key]
        name = operator.operator if operator is not None else "identity"
        routine = _INDEPENDENT_ROUTINES.get(name)
        if routine is None:
            audit.add_check(f"coverage:{key}", "run_record", key, "rejected", operator=name,
                            detail=f"no independent routine in this verifier covers risk operator {name!r}; "
                                   "the item is not audited, and the audit refuses to qualify what it cannot "
                                   "audit — no nominal substitution")
            audit.finding("operator_unverified", f"{key} is scored by {name!r}, which no independent routine "
                                                 "covers; the verdict refuses it rather than pass it")
        else:
            audit.add_check(f"coverage:{key}", "run_record", key, "ok", operator=name, detail=routine)


def _scored_checks(audit: _Audit, objective_operator: Any,
                   constraint_operators: Mapping[str, Any]) -> None:
    """Every statistic that needs the sample: satisfaction probability, expectation, chance, CVaR.

    Every interval here states what it assumes of the draws behind it, and the
    audit grants an interval only to a sample whose provenance supports it
    (E16C-05). An IID-only bound — Clopper-Pearson, Student-t, bootstrap,
    Hoeffding — over a low-discrepancy or stratified batch is not a looser
    truth but a different experiment's arithmetic, so it is withheld: the
    certificate keeps its point estimate, drops to status ``undefined`` with a
    ``tier_downgrade`` marker, the check goes ``inconclusive``, and the verdict
    cannot be ``qualified``. A scrambled-Sobol batch with replicates is the
    one exception that earns an interval by right: the expectation's estimate
    is the mean over independently scrambled replicates and its interval the
    Student-t across their means — the standard randomized-QMC error estimator,
    valid because each scramble is an independent randomization of the same
    unbiased rule.
    """
    from orbitopt.uncertainty import iid_compatible, rqmc_compatible

    n = len(audit.violates)
    if n == 0:
        return
    confidence = audit.options.confidence
    provenance = audit.options.provenance
    iid = iid_compatible(provenance)
    rqmc = rqmc_compatible(provenance) and audit.options.rqmc_replicates >= 2

    def withheld(statistic: str) -> None:
        audit.finding(
            "iid_bound_provenance_incompatible",
            f"{statistic}: the interval assumes i.i.d. draws and the sample provenance is {provenance!r}; "
            "the point estimate is recorded, the interval is withheld, and the certificate is downgraded to "
            "a measurement")

    if audit.failures:
        audit.add_check("failures:evaluation", "numerical_falsification", "design", "falsified",
                        failed_draws=audit.failures, n=n,
                        detail=f"the reference simulator raised for {audit.failures} of {n} drawn scenarios; a "
                               "scenario the design cannot be scored under is a scenario it fails")
    any_violation = sum(audit.violates)
    successes = n - any_violation
    estimate = successes / n
    if iid:
        feasibility_two_sided = _clopper_pearson(successes, n, confidence)
        joint_lower, _ = _cp_one_sided(successes, n, confidence)
        _, violation_upper = _cp_one_sided(any_violation, n, confidence)
        audit.certificates["feasibility_probability"] = {
            "status": "ok", "scope": "joint_all_constraints", "empirical_rate": estimate,
            "estimate": estimate, "certified_lower_bound": joint_lower,
            "confidence_level": confidence, "confidence": confidence, "sample_size": n, "n": n,
            "violating_draws": any_violation, "violation_upper_bound": violation_upper,
            "provenance": provenance,
            "clopper_pearson": [feasibility_two_sided.lower, feasibility_two_sided.upper],
            "bonferroni": _joint_bonferroni_certificate(audit, confidence),
            "method": "exact one-sided Clopper-Pearson lower bound on the all-constraints-satisfied count; "
                      "clopper_pearson reports the equal-tailed two-sided interval for reference only"}
        audit.add_check("feasibility", "statistical_certificate", "all constraints", "ok",
                        satisfaction_interval=[feasibility_two_sided.lower, feasibility_two_sided.upper],
                        interval=[feasibility_two_sided.lower, feasibility_two_sided.upper],
                        certified_lower_bound=joint_lower, n=n, sample_size=n, confidence=confidence,
                        confidence_level=confidence)
    else:
        withheld("the feasibility probability")
        audit.certificates["feasibility_probability"] = {
            "status": "undefined", "scope": "joint_all_constraints", "empirical_rate": estimate,
            "estimate": estimate, "n": n, "sample_size": n, "confidence": confidence,
            "confidence_level": confidence, "violating_draws": any_violation, "provenance": provenance,
            "clopper_pearson": None, "tier_downgrade": "measurement_only",
            "detail": "Clopper-Pearson is an exact interval for an i.i.d. Bernoulli count; a non-i.i.d. batch "
                      "is not binomially distributed, so the point estimate stands as a measurement and no "
                      "interval is issued"}
        audit.add_check("feasibility", "statistical_certificate", "all constraints", "inconclusive",
                        estimate=estimate, n=n, provenance=provenance, tier_downgrade="measurement_only",
                        detail=f"the drawn sample is {provenance}, not IID: no IID-compatible bound exists for "
                               "the violation probability, so this check cannot certify")

    values = audit.values
    if values:
        alpha = objective_operator.alpha if objective_operator is not None and objective_operator.operator == "cvar" \
            else audit.options.cvar_alpha
        if iid:
            mean, lo, hi = _t_interval(values, confidence)
            boot = _bootstrap_interval(values, lambda d: float(sum(d) / len(d)), confidence,
                                       audit.options.bootstrap_replicates, audit.options.seed + 77)
            hoff = _hoeffding_interval(values, confidence, audit.options.value_range)
            audit.certificates["expected_objective"] = {
                "status": "ok", "sense": "minimisation", "estimate": mean, "t_interval": [lo, hi],
                "bootstrap_interval": list(boot) if boot else None,
                "bootstrap_status": "ok" if boot else "not_run",
                "hoeffding_interval": list(hoff) if hoff else None,
                "hoeffding_status": "ok" if hoff else "undefined",
                "n": len(values), "confidence": confidence, "provenance": provenance,
                "method": "unbiased out-of-sample mean; Student-t, percentile bootstrap and, when a value range is "
                          "declared, Hoeffding intervals"}
            audit.add_check("expectation:objective", "statistical_certificate", f"objective/{audit.objective.name}",
                            "ok", estimate=mean, interval=[lo, hi], n=len(values), confidence=confidence)
        elif rqmc:
            means = [float(sum(batch) / len(batch)) for batch in audit.replicate_values if batch]
            mean, lo, hi = _t_interval(means, confidence)
            audit.certificates["expected_objective"] = {
                "status": "ok", "sense": "minimisation", "estimate": mean, "t_interval": [lo, hi],
                "bootstrap_interval": None, "bootstrap_status": "undefined",
                "hoeffding_interval": None, "hoeffding_status": "undefined",
                "n": len(values), "confidence": confidence, "provenance": "RANDOMIZED_QMC",
                "replicates": len(means), "replicate_seeds": list(audit.options.replicate_seeds()),
                "replicate_means": means,
                "method": "randomized QMC: mean over independently scrambled Sobol replicates, Student-t "
                          "interval across the replicate means; bootstrap and Hoeffding intervals are IID "
                          "statements and were withheld"}
            audit.add_check("expectation:objective", "statistical_certificate", f"objective/{audit.objective.name}",
                            "ok", estimate=mean, interval=[lo, hi], n=len(values), replicates=len(means),
                            confidence=confidence)
        else:
            withheld("the expected objective")
            mean = sum(values) / len(values)
            audit.certificates["expected_objective"] = {
                "status": "undefined", "sense": "minimisation", "estimate": mean, "n": len(values),
                "confidence": confidence, "provenance": provenance, "t_interval": None,
                "tier_downgrade": "measurement_only",
                "detail": "the sample carries no provenance-compatible error estimator: a Student-t, bootstrap or "
                          "Hoeffding interval assumes i.i.d. draws, and replicate-based RQMC error estimation "
                          "needs independently scrambled batches; the mean stands as a measurement only"}
            audit.add_check("expectation:objective", "statistical_certificate", f"objective/{audit.objective.name}",
                            "inconclusive", estimate=mean, n=len(values), provenance=provenance,
                            tier_downgrade="measurement_only",
                            detail=f"the drawn sample is {provenance}, not IID: no IID-compatible interval "
                                   "exists for the expectation, so this check cannot certify")
        if alpha is not None:
            import numpy as np

            if iid:
                data = np.asarray(values, dtype=float)
                estimate = _tail_mean(data, float(alpha))
                tail = _bootstrap_interval(values, lambda d: _tail_mean(d, float(alpha)), confidence,
                                           audit.options.bootstrap_replicates, audit.options.seed + 91)
                var_estimate = float(np.quantile(data, float(alpha)))
                var_interval = _bootstrap_interval(values, lambda d: float(np.quantile(d, float(alpha))), confidence,
                                                   audit.options.bootstrap_replicates, audit.options.seed + 149)
                audit.certificates["cvar"] = {"status": "ok", "sense": "minimisation", "alpha": float(alpha),
                                              "estimate": estimate, "bootstrap_interval": list(tail) if tail else None,
                                              "bootstrap_status": "ok" if tail else "not_run",
                                              "value_at_risk": var_estimate,
                                              "value_at_risk_interval": list(var_interval) if var_interval else None,
                                              "value_at_risk_status": "ok" if var_interval else "not_run",
                                              "n": len(values), "confidence": confidence,
                                              "provenance": provenance,
                                              "method": f"plug-in CVaR and VaR at alpha={float(alpha):g} over the "
                                                       "independent sample, percentile bootstrap intervals"}
                audit.add_check("cvar:objective", "statistical_certificate", f"objective/{audit.objective.name}", "ok",
                                estimate=estimate, interval=list(tail) if tail else None, alpha=float(alpha),
                                value_at_risk=var_estimate, n=len(values), confidence=confidence)
            else:
                withheld("the CVaR")
                data = np.asarray(values, dtype=float)
                tail_mean = _tail_mean(data, float(alpha))
                audit.certificates["cvar"] = {
                    "status": "undefined", "sense": "minimisation", "alpha": float(alpha),
                    "estimate": tail_mean, "bootstrap_interval": None,
                    "bootstrap_status": "undefined", "value_at_risk": float(np.quantile(data, float(alpha))),
                    "value_at_risk_interval": None, "value_at_risk_status": "undefined", "n": len(values),
                    "confidence": confidence,
                    "provenance": provenance, "tier_downgrade": "measurement_only",
                    "detail": "the CVaR plug-in and its bootstrap interval assume i.i.d. draws; the tail mean "
                              "over a non-i.i.d. batch is a measurement only"}
                audit.add_check("cvar:objective", "statistical_certificate", f"objective/{audit.objective.name}",
                                "inconclusive", estimate=tail_mean, alpha=float(alpha),
                                n=len(values), provenance=provenance, tier_downgrade="measurement_only",
                                detail=f"the drawn sample is {provenance}, not IID: the bootstrap interval is "
                                       "withheld, so this check cannot certify")
        if objective_operator is not None and objective_operator.operator == "mean_variance":
            import numpy as np

            lam = float(objective_operator.risk_aversion)

            def _mv(d: Any) -> float:
                return float(np.mean(d) + lam * np.var(d))

            point = _mv(np.asarray(values, dtype=float))
            if iid:
                tail = _bootstrap_interval(values, _mv, confidence, audit.options.bootstrap_replicates,
                                           audit.options.seed + 113)
                audit.certificates["mean_variance"] = {"status": "ok", "sense": "minimisation",
                                                       "risk_aversion": lam, "estimate": point,
                                                       "bootstrap_interval": list(tail) if tail else None,
                                                       "bootstrap_status": "ok" if tail else "not_run",
                                                       "n": len(values), "confidence": confidence,
                                                       "provenance": provenance,
                                                       "method": f"plug-in mean + {lam:g} * population variance over "
                                                                 "the independent sample, percentile bootstrap "
                                                                 "interval"}
                audit.add_check("mean_variance:objective", "statistical_certificate",
                                f"objective/{audit.objective.name}", "ok", estimate=point,
                                interval=list(tail) if tail else None, risk_aversion=lam, n=len(values),
                                confidence=confidence)
            else:
                withheld("the mean-variance value")
                audit.certificates["mean_variance"] = {
                    "status": "undefined", "sense": "minimisation", "risk_aversion": lam, "estimate": point,
                    "bootstrap_interval": None, "bootstrap_status": "undefined", "n": len(values),
                    "confidence": confidence, "provenance": provenance, "tier_downgrade": "measurement_only",
                    "detail": "the mean-variance plug-in and its bootstrap interval assume i.i.d. draws; the "
                              "plug-in over a non-i.i.d. batch is a measurement only"}
                audit.add_check("mean_variance:objective", "statistical_certificate",
                                f"objective/{audit.objective.name}", "inconclusive", estimate=point,
                                risk_aversion=lam, n=len(values), provenance=provenance,
                                tier_downgrade="measurement_only",
                                detail=f"the drawn sample is {provenance}, not IID: the bootstrap interval is "
                                       "withheld, so this check cannot certify")
    else:
        audit.certificates["expected_objective"] = {
            "status": "not_run",
            "detail": "the simulator produced no scored scenario; the expectation was not estimated"}

    for c in audit.inner.constraints:
        operator = constraint_operators.get(c.name)
        column = [m for m in audit.margin[c.name]]
        finite = [m for m in column if math.isfinite(m)]
        k = sum(1 for m in column if not math.isfinite(m) or m > 1.0)
        entry: dict[str, Any] = {"status": "ok" if iid else "undefined", "empirical_rate": k / len(column),
                                 "violating_draws": k, "n": len(column), "sample_size": len(column),
                                 "confidence_level": confidence, "confidence": confidence,
                                 "violation_probability_interval": None, "provenance": provenance,
                                 "mean_margin": (sum(finite) / len(finite)) if finite else None,
                                 "mean_margin_status": "ok" if finite else "undefined"}
        if not iid:
            withheld(f"the violation probability of constraint {c.name!r}")
            entry["tier_downgrade"] = "measurement_only"
            entry["method"] = "point counts only: the violating-draw count is a measurement, and no IID-compatible " \
                              "binomial interval exists for this provenance"
            if operator is not None and operator.operator == "chance":
                epsilon = float(operator.epsilon)
                entry["epsilon"] = epsilon
                audit.certificates[f"chance:{c.name}"] = entry
                audit.add_check(f"chance:{c.name}", "statistical_certificate", f"constraint/{c.name}", "inconclusive",
                                epsilon=epsilon, violation_interval=None, n=len(column), provenance=provenance,
                                tier_downgrade="measurement_only",
                                detail=f"the drawn sample is {provenance}, not IID: the chance constraint cannot "
                                       "be decided by a binomial bound")
            elif operator is not None and operator.operator == "expectation":
                if finite and len(finite) == len(column):
                    audit.add_check(f"expectation:{c.name}", "statistical_certificate", f"constraint/{c.name}",
                                    "inconclusive", estimate=entry["mean_margin"], interval=None, n=len(finite),
                                    provenance=provenance, tier_downgrade="measurement_only",
                                    detail=f"the drawn sample is {provenance}, not IID: the mean "
                                           "violation is a measurement with no compatible interval")
                else:
                    audit.add_check(f"expectation:{c.name}", "statistical_certificate", f"constraint/{c.name}",
                                    "falsified", detail="the simulator raised for at least one drawn scenario")
                audit.certificates[f"expectation:{c.name}"] = entry
            else:
                audit.certificates.setdefault(f"violation:{c.name}", entry)
            continue
        cp = _clopper_pearson(k, len(column), confidence)
        one_lower, one_upper = _cp_one_sided(k, len(column), confidence)
        entry["violation_probability_interval"] = [cp.lower, cp.upper]
        entry["one_sided_violation_interval"] = [one_lower, one_upper]
        entry["certified_violation_lower_bound"] = one_lower
        entry["certified_violation_upper_bound"] = one_upper
        entry["certified_satisfaction_lower_bound"] = max(0.0, 1.0 - one_upper)
        entry["method"] = "Clopper-Pearson exact binomial interval on the violating-draw count; " \
                          "one-sided endpoints are the finite-sample certificate bounds"
        if operator is not None and operator.operator == "chance":
            epsilon = float(operator.epsilon)
            status = "ok" if one_upper <= epsilon else ("rejected" if one_lower > epsilon else "inconclusive")
            entry["epsilon"] = epsilon
            entry["status"] = status
            audit.certificates[f"chance:{c.name}"] = entry
            audit.add_check(f"chance:{c.name}", "statistical_certificate", f"constraint/{c.name}", status,
                            epsilon=epsilon, violation_interval=[one_lower, one_upper],
                            violation_probability_interval=[cp.lower, cp.upper],
                            certified_violation_upper_bound=one_upper, n=len(column),
                            sample_size=len(column), confidence_level=confidence)
        elif operator is not None and operator.operator == "expectation":
            if finite and len(finite) == len(column):
                mean, lo, hi = _t_interval(finite, confidence)
                entry["mean_violation_interval"] = [lo, hi]
                status = "ok" if hi <= 1.0 else ("rejected" if lo > 1.0 else "inconclusive")
                audit.add_check(f"expectation:{c.name}", "statistical_certificate", f"constraint/{c.name}", status,
                                interval=[lo, hi], n=len(finite))
            else:
                status = "falsified"
                bad = next(i for i, m in enumerate(column) if not math.isfinite(m) or m > 1.0)
                audit.trace("sampled", bad, audit.xi_at(bad), {c.name: math.inf}, math.inf, None,
                            "the simulator raised for at least one drawn scenario of this expectation "
                            "constraint; an unscored scenario is a failure")
                audit.add_check(f"expectation:{c.name}", "statistical_certificate", f"constraint/{c.name}",
                                "falsified", detail="the simulator raised for at least one drawn scenario")
            audit.certificates[f"expectation:{c.name}"] = entry
        elif operator is not None and operator.operator == "cvar":
            entry["cvar_alpha"] = float(operator.alpha)
            if finite and len(finite) == len(column):
                import numpy as np

                alpha = float(operator.alpha)
                estimate = _tail_mean(np.asarray(finite), alpha)
                tail = _bootstrap_interval(finite, lambda d, a=alpha: _tail_mean(d, a), confidence,
                                           audit.options.bootstrap_replicates, audit.options.seed + 91)
                var_estimate = float(np.quantile(np.asarray(finite), alpha))
                entry["cvar_margin"] = estimate
                entry["cvar_margin_interval"] = list(tail) if tail else None
                entry["value_at_risk"] = var_estimate
                status = ("ok" if tail and tail[1] <= 1.0 else "rejected" if tail and tail[0] > 1.0
                          else "inconclusive")
                audit.add_check(f"cvar:constraint:{c.name}", "statistical_certificate", f"constraint/{c.name}",
                                status, estimate=estimate, interval=list(tail) if tail else None, alpha=alpha,
                                value_at_risk=var_estimate, n=len(finite),
                                detail="CVaR of the violation margin (allowances); the constraint holds when it "
                                       "stays within one allowance")
            else:
                status = "falsified"
                audit.add_check(f"cvar:constraint:{c.name}", "statistical_certificate", f"constraint/{c.name}",
                                "falsified", detail="the simulator raised for at least one drawn scenario, and an "
                                                    "evaluation failure is a violation the tail mean must carry")
            audit.certificates[f"cvar:{c.name}"] = entry
        else:
            audit.certificates.setdefault(f"violation:{c.name}", entry)


def _hard_checks(audit: _Audit, constraint_operators: Mapping[str, Any]) -> None:
    """Any draw that breaks a hard (non-chance, non-worst-case, non-expectation) constraint is a falsification.

    Constraints scored by a statistical or set operator are graded by their own
    routine — ``_scored_checks`` for chance, expectation and CVaR,
    ``_worst_case_checks`` for worst-case, ``_dro_checks`` for
    ``dro_expectation`` — never by a single bad draw: one violating scenario
    breaks a hard constraint but says nothing about a chance, CVaR, DRO or
    mean-variance allowance, so treating it as a falsification would refute an
    honest solution.
    """
    for c in audit.inner.constraints:
        operator = constraint_operators.get(c.name)
        if operator is not None and operator.operator in ("chance", "worst_case", "expectation", "cvar",
                                                          "dro_expectation", "mean_variance"):
            continue
        column = audit.margin.get(c.name) or []
        if not column:
            audit.add_check(f"hard:{c.name}", "numerical_falsification", f"constraint/{c.name}", "not_run",
                            detail="no scenario produced a reading for this hard constraint; it was never "
                                   "checked")
            audit.gap("hard_unscored", f"hard constraint {c.name!r} was never scored; the contract cannot be "
                                       "graded on it", f"constraint/{c.name}")
            continue
        bad = [i for i, m in enumerate(column) if not math.isfinite(m) or m > 1.0]
        if bad:
            for i in bad[:audit.options.traces_max]:
                audit.trace("nominal" if audit.nominal_only else "sampled", i, audit.xi_at(i),
                            {c.name: column[i]}, column[i], None,
                            f"scenario {i} breaks hard constraint {c.name!r}")
            audit.add_check(f"hard:{c.name}", "numerical_falsification", f"constraint/{c.name}", "falsified",
                            violating_draws=len(bad), detail="a constraint without a chance, worst-case or "
                                                             "expectation operator must hold under every "
                                                             "scenario; a drawn scenario broke it")
        else:
            audit.add_check(f"hard:{c.name}", "numerical_falsification", f"constraint/{c.name}", "ok",
                            detail="no drawn scenario broke the hard constraint (falsification search, not proof)")


def _worst_case_checks(audit: _Audit, objective_operator: Any, constraint_operators: Mapping[str, Any]) -> None:
    """Adversarial search over every declared set, and every claimed worst case held to the design's own score.

    A constraint the search drives past one allowance falsifies on its own. A
    claimed worst case falsifies when the search beats it, or when the
    scenario recorded for it lies outside the set or does not score the
    claimed value. An objective with no claimed worst case has nothing to
    pass: its check is ``not_run`` and the adversary's reading stays a
    measurement in the certificate.
    """
    claims = audit.candidate.claims
    items = {f"objective/{audit.objective.name}": objective_operator,
             **{f"constraint/{c.name}": constraint_operators.get(c.name) for c in audit.inner.constraints}}
    targets = [key for key, op in items.items() if op is not None and op.operator == "worst_case"]
    targets += [key for key in claims.worst_case if key in items and key not in targets]
    for key in sorted(set(claims.worst_case) - set(items)):
        audit.finding("claim_unknown_item", f"the worst-case claim {key!r} names no item of the problem")
    for key in targets:
        kind, _, name = key.partition("/")
        operator = items[key]
        ir_set = audit.up.uncertainty.set_named(operator.set) if operator is not None and operator.set else None
        if ir_set is None:
            ir_set = next(iter(audit.up.uncertainty.sets), None)
        if ir_set is None:
            audit.add_check(f"worst_case:{key}", "numerical_falsification", key, "not_run",
                            detail="no uncertainty set is declared to search")
            audit.gap("operator_not_graded", f"the worst-case contract on {key} was not checked: no "
                                             "uncertainty set is declared to search", key)
            continue
        try:
            adversary = _Adversary(audit, ir_set)
            score, xi, spent = adversary.search(key)
        except Exception as exc:  # noqa: BLE001 - an adversary that cannot run is an honest not_run
            audit.add_check(f"worst_case:{key}", "numerical_falsification", key, "not_run",
                            detail=f"the adversary could not run on this set: {type(exc).__name__}: {exc}")
            audit.gap("operator_not_graded", f"the worst-case contract on {key} was not checked: the "
                                             f"adversary could not run on the declared set "
                                             f"({type(exc).__name__}: {exc})", key)
            continue
        if not math.isfinite(score) and xi is None:
            audit.add_check(f"worst_case:{key}", "numerical_falsification", key, "not_run",
                            detail="no starting point of the adversary was feasible or scoreable")
            audit.gap("operator_not_graded", f"the worst-case contract on {key} was not checked: no starting "
                                             "point of the adversary was feasible or scoreable inside the set",
                      key)
            continue
        audit.evaluations += spent
        found = dict(zip(adversary.names, (float(v) for v in xi)))
        claim = claims.worst_case.get(key)
        constraint = next((c for c in audit.inner.constraints if c.name == name), None) if kind == "constraint" \
            else None
        # the claim on the adversary's scale: minimisation value, or violation margin in allowances
        claimed = None if not _number(claim) else float(claim) if constraint is None \
            else constraint.violation(float(claim)) / _scale(constraint, audit.tol)
        slack = 1.0 if constraint is not None else (
            audit.inner.verification.objective_rtol * max(1.0, abs(claimed)) if claimed is not None else 0.0)
        status, detail = "ok", "the search found no set-feasible scenario past one allowance"
        if constraint is not None and score > 1.0:
            status = "falsified"
            detail = ("the adversary found a set-feasible scenario violating the worst-case constraint by "
                      f"{score:.3g} allowance(s)")
            audit.trace("adversarial", None, found, {name: score}, score, None, detail)
        elif claimed is not None and score > claimed + slack:
            status = "falsified"
            detail = (f"the adversary reached {score:.6g}, worse than the claimed worst case {claimed:.6g} "
                      f"({'allowances' if constraint is not None else 'minimisation sense'})")
            audit.trace("adversarial", None, found, {name: score}, score if constraint is not None else None,
                        claimed if constraint is None else None, detail)
        elif claimed is not None and key in claims.scenarios:
            status, detail = _recorded_scenario(audit, adversary, key, claimed, slack)
        elif claimed is not None:
            detail = f"the search found nothing worse than the claimed worst case {claimed:.6g}"
        elif constraint is None and math.isinf(score) and score > 0.0:
            status = "falsified"
            detail = ("the reference simulator produced no finite reading at a set-feasible scenario inside "
                      "the searched set; a scenario the design cannot be scored under is a scenario it fails")
            audit.trace("adversarial", None, found, {}, math.inf, None, detail)
        elif constraint is None:
            status = "not_run"
            detail = ("no worst-case value is claimed for this item, so there is nothing to pass; the adversary's "
                      "best reading is recorded as a measurement only")
        audit.certificates[f"worst_case:{key}"] = {
            "status": "falsified" if status == "falsified" else "ok", "search": "pattern search over declared set",
            "set": ir_set.name, "set_kind": ir_set.kind, "adversary_score": score if math.isfinite(score) else None,
            "adversary_score_status": "ok" if math.isfinite(score) else "undefined",
            "scenario": found, "claim": claimed, "claim_status": "ok" if claimed is not None else "not_run",
            "evaluations": spent,
            "method": "search-based falsification: a violation found refutes; none found bounds only this search"}
        audit.add_check(f"worst_case:{key}", "numerical_falsification", key, status,
                        set=ir_set.name, adversary_score=score if math.isfinite(score) else None,
                        evaluations=spent, detail=detail)


def _recorded_scenario(audit: _Audit, adversary: _Adversary, key: str, claimed: float,
                       slack: float) -> tuple[str, str]:
    """``(status, detail)`` for the scenario a result recorded as its worst case: in the set, and scoring the claim."""
    recorded = {k: float(v) for k, v in audit.candidate.claims.scenarios[key].items() if _number(v)}
    point = [recorded.get(axis) for axis in adversary.names]
    kind, _, name = key.partition("/")
    objective = claimed if kind == "objective" else None
    if any(v is None for v in point) or not adversary.kernel.contains(point, tol=1e-7):
        detail = "the scenario recorded as the worst case lies outside the declared set"
        audit.trace("recorded", None, recorded, {}, None, objective, detail)
        return "falsified", detail
    reading = adversary.readings(point)[key]
    audit.evaluations += 1
    if not math.isfinite(reading) or abs(reading - claimed) > slack:
        detail = (f"the design scores {reading:.6g} at its recorded worst-case scenario, not the claimed "
                  f"{claimed:.6g}")
        audit.trace("recorded", None, recorded, {name: reading}, reading if kind == "constraint" else None,
                    objective, detail)
        return "falsified", detail
    return "ok", (f"the search found nothing worse than the claimed worst case {claimed:.6g}, and the design "
                  "scores it at the recorded scenario")


def _item_scores(audit: _Audit, key: str, variant: OptimizationProblem) -> float | None:
    """The target item's score at one variant of the problem: the margin in allowances, or the minimisation value."""
    kind, _, name = key.partition("/")
    try:
        ev = variant.evaluate(audit.candidate.x, audit.tools)
    except (EvaluationError, KeyError, TypeError, ValueError):
        return None
    if kind == "objective":
        return audit.sign * float(ev.objectives[audit.objective.name])
    constraint = next(c for c in audit.inner.constraints if c.name == name)
    return constraint.violation(float(ev.residuals[name])) / _scale(constraint, audit.tol)


def _reference_grid(am: Any) -> tuple[Any, Any] | None:
    """The joint atom grid of a ball set's per-axis empirical references: product positions and weights.

    No thinning: a thinned reference is a different law, and a law inside the
    ball around a thinned reference need not be inside the ball around the
    declared one. A grid beyond 4096 atoms is refused rather than approximated.
    """
    import numpy as np

    if not am.reference or any(law.kind != "empirical" for law in am.reference):
        return None
    positions, weights = [], []
    for law in am.reference:
        values = [float(v) for v in law.samples]
        weights.append(np.asarray(law.weights if law.weights is not None else [1.0 / len(values)] * len(values),
                                  dtype=float))
        positions.append(np.asarray(values, dtype=float))
    total = 1
    for values in positions:
        total *= len(values)
    if total > 4096:
        return None
    index = np.stack(np.meshgrid(*[np.arange(len(w)) for w in weights], indexing="ij"), axis=-1).reshape(-1,
                                                                                                          len(weights))
    grid = np.stack([positions[i][index[:, i]] for i in range(len(positions))], axis=1)
    mass = np.ones(len(grid))
    for i, w in enumerate(weights):
        mass = mass * w[index[:, i]]
    return grid, mass / float(mass.sum())


def _shifted_scores(audit: _Audit, axes: list[str], rows: Any, shift: Any, key: str) -> list[Any]:
    """``(score, xi)`` per shifted row, scored through ``evaluate`` alone; failures are dropped."""
    from dataclasses import replace

    base = {p.name: float(p.value) for p in audit.inner.parameters}
    out = []
    for row in rows:
        values = dict(base)
        values.update({a: float(v) + float(s) for a, v, s in zip(axes, row, shift)})
        variant = replace(audit.inner, parameters=tuple(replace(p, value=values[p.name]) if p.name in values
                                                        else p for p in audit.inner.parameters))
        score = _item_scores(audit, key, variant)
        if score is not None:
            out.append((score, {a: values[a] for a in axes}))
    return out


def _dro_checks(audit: _Audit, objective_operator: Any, constraint_operators: Mapping[str, Any]) -> None:
    """Every ``dro_expectation`` item audited against explicit laws built inside its declared ambiguity set.

    A sampler cannot range over a set of laws, so this verifier *constructs*
    members of the set and scores the design under each, by name:

    * a **moment set** admits translating the declared law: the shift lands the
      law's mean on the set boundary toward the declared mean (or along one
      axis beyond it), and the drawn rows shifted by that vector are a sample
      from that law — its expectation gets a Bonferroni-tightened Student-t
      interval. A second-moment set also requires the shifted law's variance
      under the declared cap, which a one-sided chi-square upper bound certifies.
      Where the set declares an interval support the verifier also scores the
      **two-point law on its ends** exactly: a law with its mean on the box
      boundary and all its mass on the two ends is a member the declared law
      never draws and a reference grid never scores, and its expectation is the
      chord an exact continuous certificate claims to have attained.
    * a **Wasserstein ball** admits translating its reference by any vector of
      ground cost at most the radius: the axis shifts at full radius that stay
      inside a declared support, and the reference itself (cost 0), are
      evaluated exactly on the reference's atom grid — no sampling error.
    * a **total-variation ball** admits moving ``radius`` of the reference's
      mass onto the best-scored atom, taken from the lowest-scored atoms first
      and never more than an atom holds.

    Each law's expectation is a lower bound on the DRO value, and every number
    is exact or carries its own interval: a claim below the strongest such
    bound is refuted (``falsified``, with the law's worst scenario as trace), a
    constraint driven past one allowance the same way. The claim is never
    checked against the nominal scenario — that would be nominal substitution
    with extra steps.
    """
    items = {f"objective/{audit.objective.name}": objective_operator,
             **{f"constraint/{c.name}": constraint_operators.get(c.name) for c in audit.inner.constraints}}
    for key, operator in sorted(items.items()):
        if operator is None or operator.operator != "dro_expectation":
            continue
        name = key.partition("/")[2]
        constraint = next((c for c in audit.inner.constraints if c.name == name), None) if \
            key.startswith("constraint/") else None
        am = next((a for a in audit.up.uncertainty.ambiguity_sets if a.name == operator.ambiguity), None)
        if am is None:
            audit.add_check(f"dro:{key}", "numerical_falsification", key, "not_run",
                            detail=f"ambiguity set {operator.ambiguity!r} is not declared; the item cannot be "
                                   "audited")
            audit.finding("ambiguity_set_missing", f"{key} names ambiguity set {operator.ambiguity!r}, which the "
                                                   "uncertainty section does not declare")
            continue
        support = audit.up.uncertainty.set_named(am.support) if am.support else None
        sampled = set(audit.drawn[0]) if audit.drawn and not audit.nominal_only else set()
        axes = [n for n in am.names if n in sampled]
        laws, notes = [], []
        if am.kind == "moment":
            if axes:
                moment_laws, moment_notes = _dro_moment_laws(audit, am, axes, support, key)
                laws.extend(moment_laws)
                notes.extend(moment_notes)
            else:
                notes.append("the moment set ranges over axes the uncertainty section declares no samplable law for")
            chord_laws, chord_notes = _dro_chord_laws(audit, am, support, key)
            laws.extend(chord_laws)
            notes.extend(chord_notes)
        elif am.kind in ("wasserstein", "total-variation"):
            grid = _reference_grid(am)
            if grid is None:
                notes.append("the ball set carries no rebuildable empirical reference within 4096 joint atoms")
            else:
                laws, extra = _dro_ball_laws(audit, am, grid, key, support)
                notes.extend(extra)
        else:
            notes.append(f"ambiguity kind {am.kind!r} on axes this verifier cannot turn into constructed laws")
        if not laws:
            audit.add_check(f"dro:{key}", "numerical_falsification", key, "not_run",
                            ambiguity=am.name, ambiguity_kind=am.kind,
                            detail="; ".join(notes) or "no member law of the set could be constructed")
            continue
        claim = audit.candidate.claims.dro.get(key)
        claimed = None
        if _number(claim):
            claimed = float(claim) if constraint is None else \
                constraint.violation(float(claim)) / _scale(constraint, audit.tol)
        best = max(laws, key=lambda law: law[1])
        law_name, bound, scenario = best[0], best[1], best[2]
        audit.evaluations += sum(law[3] for law in laws)
        slack = audit.inner.verification.objective_rtol * max(1.0, abs(claimed)) if claimed is not None else 0.0
        status, detail = "ok", ""
        if constraint is not None and bound > 1.0:
            status = "falsified"
            detail = (f"under the constructed set-member law {law_name!r} the expectation of the violation margin "
                      f"is at least {bound:.4g}: the DRO constraint fails under a law inside the set")
            audit.trace("adversarial", None, scenario, {name: bound}, bound, None, detail)
        elif claimed is not None and bound > claimed + slack:
            status = "falsified"
            detail = (f"the constructed law {law_name!r} inside the ambiguity set already scores {bound:.6g}, "
                      f"worse than the claimed DRO value {claimed:.6g}: the bound cannot hold over the set")
            audit.trace("adversarial", None, scenario, {name: bound} if constraint is not None else {},
                        bound if constraint is not None else None, claimed if constraint is None else None, detail)
        elif claimed is None and constraint is None:
            status = "not_run"
            detail = ("no DRO value is claimed for this item, so there is nothing to pass; the strongest "
                      "constructed law's expectation is recorded as a measurement only")
        else:
            detail = (f"every constructed law inside the ambiguity set scores within the claimed bound; the "
                      f"strongest, {law_name!r}, reaches {bound:.6g}")
        audit.certificates[f"dro:{key}"] = {
            "status": "falsified" if status == "falsified" else "ok", "ambiguity": am.name,
            "ambiguity_kind": am.kind, "laws_constructed": len(laws),
            "worst_law": law_name, "lower_bound": bound, "lower_bound_scenario": scenario,
            "claim": claimed, "claim_status": "ok" if claimed is not None else "not_run",
            "detail": "; ".join(notes) if notes else None,
            "method": "explicit set-member laws (mean-shifted declared law; reference-atom transport laws; "
                      "support-end chord laws); each expectation bounds the DRO value from below"}
        audit.add_check(f"dro:{key}", "numerical_falsification", key, status, ambiguity=am.name,
                        lower_bound=bound, detail=detail)


def _dro_chord_laws(audit: _Audit, am: Any, support: Any, key: str) -> tuple[list[Any], list[str]]:
    """Exact two-point member laws on the ends of the declared support of a first-moment set.

    A law with mass ``(b-m)/(b-a)`` on one end of a confined axis and the rest on
    the other has mean ``m``, so anywhere its two atoms lie inside the declared
    support it is a member of the set; its expectation is the chord value an
    exact continuous certificate claims to have attained. These are the members a
    sample of the declared law never draws and a grid over reference atoms never
    scores: a claimed DRO value below one is refuted exactly, with no sampling
    error to excuse the gap.
    """
    if am.moments == "second":
        return [], ["a second-moment set's chord needs its variance certified too; no chord law constructed"]
    if support is None or support.kind != "interval" or support.lower is None or support.upper is None:
        return [], ["the moment set declares no interval support, so its continuum has no ends to attack"]
    base = {p.name: float(p.value) for p in audit.inner.parameters}
    radius = float(am.mean_radius or 0.0)
    laws, notes = [], []
    for axis in am.names:
        if axis not in base:
            notes.append(f"axis {axis!r} is not a parameter of the problem; no chord law scored on it")
            continue
        others = []
        for other in am.names:
            if other == axis:
                continue
            centre = float(am.mean[am.names.index(other)])
            if abs(base[other] - centre) > radius:
                others.append(other)
        if others:
            notes.append(f"the nominal scenario is outside the mean box on {others}; a chord law on {axis!r} "
                         "would not be a member of the set")
            continue
        if axis not in support.names:
            notes.append(f"axis {axis!r} is left unconfined by the declared support")
            continue
        j = support.names.index(axis)
        lo, hi = float(support.lower[j]), float(support.upper[j])
        if not hi > lo:
            continue
        outside = [a for a in am.names if a != axis and a in support.names
                   and not float(support.lower[support.names.index(a)]) - audit.tol <= base[a]
                   <= float(support.upper[support.names.index(a)]) + audit.tol]
        if outside:
            notes.append(f"the nominal scenario lies outside the support on {outside}; chord laws refused")
            continue
        k = am.names.index(axis)
        centre = float(am.mean[k])
        scored = _shifted_scores(audit, [axis], [[lo], [hi]], [0.0], key)
        if len(scored) < 2:
            notes.append(f"the simulator raised at the support ends of axis {axis!r}")
            continue
        low, high = scored[0][0], scored[1][0]
        for end in (centre - radius, centre + radius):
            m = min(hi, max(lo, float(end)))
            if not lo <= m <= hi:
                notes.append(f"the mean box on axis {axis!r} lies beyond its support; the set is empty there")
                continue
            weight = (hi - m) / (hi - lo)
            bound = weight * low + (1.0 - weight) * high
            worst = scored[0][1] if low >= high else scored[1][1]
            laws.append((f"support-chord law on axis {axis} at mean {m:.6g}", bound, dict(worst), 2))
    return laws, notes


def _dro_moment_laws(audit: _Audit, am: Any, axes: list[str], support: Any,
                     key: str) -> tuple[list[tuple[str, float, dict[str, float], int]], list[str]]:
    """Constructed mean-shift laws for a moment set, with t-intervals simultaneous over the candidate list.

    Translating the declared law keeps it a member of a first-moment box and,
    variance being shift-invariant, of a second-moment set whose cap the
    declared spread already satisfies. The shift is placed so the shifted
    law's mean sits on the set boundary or at the declared mean, with the
    sample mean's own half-width as the guard: the confidence intervals of the
    candidate expectations are tightened by Bonferroni over the list, so the
    reported lower bound holds simultaneously.
    """
    import numpy as np
    from scipy.stats import chi2
    from scipy.stats import t as t_dist

    from orbitopt.uncertainty import iid_compatible

    if not iid_compatible(audit.options.provenance):
        return [], [f"the mean-shift laws rest on Student-t and chi-square bounds, which assume i.i.d. draws; the "
                    f"sample provenance is {audit.options.provenance!r}, so none was constructed (E16C-05)"]
    rows = np.array([[xi[a] for a in axes] for xi in audit.drawn], dtype=float)
    if rows.ndim != 2 or not rows.size:
        return [], ["the verifier's sample does not cover the ambiguity axes"]
    n, d = rows.shape
    conf = audit.options.confidence
    mean_hat = rows.mean(axis=0)
    half = []
    for i in range(d):
        _mean, lo, hi = _t_interval(rows[:, i].tolist(), conf)
        half.append((hi - lo) / 2.0)
    declared_mean = np.asarray([am.mean[am.names.index(a)] for a in axes], dtype=float)
    radius = float(am.mean_radius or 0.0)
    notes = []
    if any(h > radius for h in half):
        return [], [(f"the sample mean is not certified inside the mean box (half-width up to {max(half):.3g} "
                     f"against radius {radius:.3g}): no shift is certifiably inside the set")]
    if am.moments == "second":
        var_upper = [(n - 1) * float(np.var(rows[:, i], ddof=1)) / float(chi2.ppf(1.0 - conf, n - 1))
                     for i in range(d)]
        cap = [float(am.cov_radius) * float(am.sd[am.names.index(a)]) for a in axes]
        if not all(u <= cap_i ** 2 for u, cap_i in zip(var_upper, cap)):
            return [], [("the declared law's variance is not certified under the set's variance cap: the shift "
                         "family is not a member of the set")]
    centred = declared_mean - mean_hat
    candidates = [("nominal law", np.zeros(d)), ("declared-mean shift", centred.copy())]
    for i, a in enumerate(axes):
        room = radius - 2.0 * half[i]
        if room > 0.0:
            for sign in (+1.0, -1.0):
                shift = centred.copy()
                shift[i] += sign * room
                candidates.append((f"axis {a} boundary shift ({sign:+.0f})", shift))
    if len(candidates) > 9:
        candidates = candidates[:9]
        notes.append("candidate shifts capped at nine laws")
    conf_each = 1.0 - (1.0 - conf) / len(candidates)
    laws: list[tuple[str, float, dict[str, float], int]] = []
    for label, shift in candidates:
        shift = np.asarray(shift, dtype=float)
        if support is not None and any(axis in support.names for axis in axes):
            bounds = {axis: (float(support.lower[support.names.index(axis)]),
                             float(support.upper[support.names.index(axis)]))
                      for axis in axes if axis in support.names}
            if any(v < lo or v > hi for axis, (lo, hi) in bounds.items()
                   for v in (rows[:, axes.index(axis)] + shift[axes.index(axis)])):
                notes.append(f"{label}: the shifted law leaves the declared support, refused")
                continue
        scored = _shifted_scores(audit, axes, rows, shift, key)
        if len(scored) < 2:
            notes.append(f"{label}: the simulator raised for too many shifted scenarios")
            continue
        scores = np.asarray([s for s, _ in scored], dtype=float)
        mean = float(scores.mean())
        sd = float(scores.std(ddof=1))
        margin = float(t_dist.ppf((1.0 + conf_each) / 2.0, len(scores) - 1)) * sd / float(np.sqrt(len(scores)))
        laws.append((label, mean - margin, scored[int(np.argmax(scores))][1], len(scores)))
    return laws, notes


def _dro_ball_laws(audit: _Audit, am: Any, grid: tuple[Any, Any], key: str,
                   support: Any) -> tuple[list[tuple[str, float, dict[str, float], int]], list[str]]:
    """Exact set-member laws for a Wasserstein or total-variation ball, read off its reference atom grid.

    The reference itself lies in the ball; translating it by a vector of
    ground cost at most the radius stays in a Wasserstein ball under any of
    the metrics the solver may choose, provided it stays inside a declared
    support; and moving ``radius`` of the reference's mass onto the best atom,
    from the lowest-scored atoms first and never more than one holds, is a
    total-variation move of exactly the budget. Every value here is exact — the
    reference grid is finite and the verifier scores all of it.
    """
    import numpy as np

    positions, weights = grid
    axes = list(am.names)
    notes = []
    if support is not None and any(axis in support.names for axis in axes):
        inside = np.ones(len(positions), dtype=bool)
        for j, axis in enumerate(axes):
            if axis in support.names:
                lo = float(support.lower[support.names.index(axis)])
                hi = float(support.upper[support.names.index(axis)])
                inside &= (positions[:, j] >= lo) & (positions[:, j] <= hi)
        if not inside.all():
            notes.append(f"{int((~inside).sum())} reference atoms lie outside the declared support: the ball "
                         "set's reference is not a feasible law, no ball law is constructed")
            return [], notes
    scores = _shifted_scores(audit, axes, positions, np.zeros(len(axes)), key)
    if len(scores) < len(positions):
        notes.append("the simulator raised at reference atoms: no ball law is constructed")
        return [], notes
    values = np.asarray([s for s, _ in scores], dtype=float)
    laws: list[tuple[str, float, dict[str, float], int]] = []
    best = int(np.argmax(values))
    laws.append(("reference law", float(weights @ values), scores[best][1], len(positions)))
    if am.kind == "total-variation":
        # move `radius` of mass onto the best atom, taken from the lowest-scored atoms first and never more
        # than an atom holds: that law is exactly `radius` away in total variation, so it is inside the ball
        moved, budget = np.array(weights, dtype=float), float(am.radius)
        for j in np.argsort(values, kind="stable"):
            if budget <= 0.0 or j == best:
                continue
            take = min(budget, float(moved[j]))
            moved[j] -= take
            moved[best] += take
            budget -= take
        laws.append(("total-variation move to the best atom", float(moved @ values), scores[best][1],
                     len(positions)))
    else:
        for j, axis in enumerate(axes):
            for sign in (+1.0, -1.0):
                shift = np.zeros(len(axes))
                shift[j] = sign * float(am.radius)
                if support is not None and axis in support.names:
                    k = support.names.index(axis)
                    lo, hi = float(support.lower[k]), float(support.upper[k])
                    if np.any(positions[:, j] + shift[j] < lo) or np.any(positions[:, j] + shift[j] > hi):
                        notes.append(f"axis {axis} shift ({sign:+.0f}): the translated reference leaves the "
                                     "declared support, so it is not a member of the set")
                        continue
                shifted = _shifted_scores(audit, axes, positions, shift, key)
                if len(shifted) < len(positions):
                    notes.append(f"axis {axis} shift: the simulator raised at shifted atoms")
                    continue
                moved = np.asarray([s for s, _ in shifted], dtype=float)
                jbest = int(np.argmax(moved))
                laws.append((f"axis {axis} transport ({sign:+.0f})", float(weights @ moved),
                             shifted[jbest][1], len(positions)))
    return laws, notes


def _law_kind(uncertainty: Any, axis: str) -> str:
    """The declared law's kind on an axis, or ``"none"`` where the axis carries no law at all."""
    law = uncertainty.distribution_of(axis)
    return "none" if law is None else str(law.kind)


_DRO_CONTINUUM_EXACT_SCOPES = ("moment_bound_exact",)
_DRO_EMPIRICAL_SCOPES = ("empirical_ambiguity_exact",)


def _dro_scope_checks(audit: _Audit, objective_operator: Any, constraint_operators: Mapping[str, Any]) -> None:
    """Every declared DRO certification boundary re-derived from the IR, never from the solver's word.

    A ``scope`` is a claim about what a number is certified *over*, which makes
    it exactly the kind of claim a solver is tempted to overreach. Each is
    therefore graded against the model alone: exactness over the continuum is
    only admissible for a first-moment set confined by a declared interval
    support, and only when the certificate's own validity flags say the grid
    carried that support and the attacked values were convex on it; an
    ``empirical`` scope is only admissible where the set's own laws are
    empirical. A scope claiming more than the model allows is ``falsified`` —
    an overclaimed boundary is a false statement about the answer, not a
    missing one. A result that declares no boundary at all is ``not_run``:
    foreign solvers' results are audited, not rewritten.
    """
    certificate = (audit.candidate.claims.analytical or {}).get("optimality_certificate")
    certificate = certificate if isinstance(certificate, Mapping) else {}
    certified_boundary = bool(certificate.get("continuous_support_certified"))
    entries = certificate.get("items")
    entries = entries if isinstance(entries, Mapping) else {}
    targets = {f"objective/{audit.objective.name}": objective_operator,
               **{f"constraint/{c.name}": constraint_operators.get(c.name) for c in audit.inner.constraints}}
    for key, operator in sorted(targets.items()):
        if operator is None or operator.operator != "dro_expectation":
            continue
        name = key.partition("/")[2]
        entry = entries.get(name)
        entry = entry if isinstance(entry, Mapping) else {}
        scope = entry.get("scope")
        if not scope:
            audit.add_check(f"dro_scope:{key}", "analytical_certificate", key, "not_run",
                            detail="the run declared no certification boundary for this item: it claims nothing "
                                   "about the continuum, so there is nothing here to refute")
            continue
        scope = str(scope)
        am = next((a for a in audit.up.uncertainty.ambiguity_sets if a.name == operator.ambiguity), None)
        support = audit.up.uncertainty.set_named(am.support) if am is not None and am.support else None
        nested = entry.get("validity")
        validity = nested if isinstance(nested, Mapping) else entry
        problems = []
        if certified_boundary and scope not in _DRO_CONTINUUM_EXACT_SCOPES:
            problems.append(f"the run declares the answer certified over the continuum while {name!r} reports "
                            f"{scope!r}, a scope that is not exact over the continuum")
        if scope in _DRO_CONTINUUM_EXACT_SCOPES:
            if am is None:
                problems.append(f"the ambiguity set {operator.ambiguity!r} the item names is not declared")
            else:
                if am.kind != "moment" or am.moments == "second":
                    problems.append(f"ambiguity set {am.name!r} is kind {am.kind!r} with moments "
                                    f"{am.moments or 'first'!r}: only a first-moment set has a worst case the "
                                    "verifier can recompute over the continuum")
                if support is None or support.kind != "interval":
                    problems.append(f"ambiguity set {am.name!r} declares no interval support to be exact over: an "
                                    "unconfined continuum has no worst case a grid value could attain")
                elif not all(axis in support.names for axis in am.names):
                    problems.append(f"ambiguity set {am.name!r} has axes the declared support leaves unconfined")
            for flag, objection in (("support_bounded", "reports an unbounded support"),
                                    ("support_carried", "reports a support its own grid does not carry"),
                                    ("convex_on_grid", "does not report convexity along the attacked axis"),
                                    ("convex_declared", "rests on no declared convexity between the atoms, "
                                                        "which atom values alone cannot establish")):
                if validity.get(flag) is not True:
                    problems.append(f"the certificate itself {objection} ({flag}={validity.get(flag)!r})")
        elif scope in _DRO_EMPIRICAL_SCOPES and am is not None:
            kinds = {axis: _law_kind(audit.up.uncertainty, axis) for axis in am.names}
            parametric = {axis: kind for axis, kind in kinds.items() if kind != "empirical"}
            if parametric:
                problems.append("the uncertainty section declares "
                                + ", ".join(f"{axis} law of kind {kind!r}" for axis, kind in sorted(parametric.items()))
                                + ": a grid over the atoms of a continuous law discretises it, so the atoms are not "
                                  "the support and a value on them is not exact over it")
        if problems:
            audit.certificates[f"dro_scope:{key}"] = {"status": "falsified", "scope": scope,
                                                      "detail": "; ".join(problems)}
            audit.add_check(f"dro_scope:{key}", "analytical_certificate", key, "falsified", scope=scope,
                            detail="; ".join(problems))
            audit.finding("dro_scope_overclaim", f"{key}: declared scope {scope!r} overclaims what the model "
                                                 f"certifies — {problems[0]}")
            continue
        audit.certificates[f"dro_scope:{key}"] = {"status": "ok", "scope": scope}
        audit.add_check(f"dro_scope:{key}", "analytical_certificate", key, "ok", scope=scope,
                        detail=f"the declared scope {scope!r} is what this ambiguity set and this certificate's own "
                               "validity allow")


def _claim_checks(audit: _Audit, objective_operator: Any, sampling: Mapping[str, Any]) -> None:
    """The solver's stated numbers matched against the independent certificates."""
    claims = audit.candidate.claims
    confidence = audit.options.confidence
    certificate = audit.certificates.get("expected_objective")
    certificate = certificate if certificate is not None and certificate.get("status") == "ok" else None
    if claims.expected_objective is not None and certificate is None:
        audit.add_check("claim:expected_objective", "statistical_certificate", "objective", "not_run",
                        claim=float(claims.expected_objective),
                        detail="no independent expectation was estimated, so the claim could not be tested")
    if claims.expected_objective is not None and certificate is not None:
        claim = float(claims.expected_objective)
        lo, hi = certificate["t_interval"]
        status = "ok" if lo <= claim <= hi else "rejected"
        detail = (f"claimed expected objective {claim:.6g} lies inside the independent {confidence:g}-level "
                  f"interval [{lo:.6g}, {hi:.6g}]" if status == "ok" else
                  f"claimed expected objective {claim:.6g} lies outside the independent {confidence:g}-level "
                  f"interval [{lo:.6g}, {hi:.6g}]: the claim is over-optimistic or the fit is overfit")
        audit.add_check("claim:expected_objective", "statistical_certificate", "objective", status,
                        claim=claim, interval=[lo, hi], n=certificate["n"], detail=detail)
    if claims.in_sample_objective is not None and certificate is not None:
        claim = float(claims.in_sample_objective)
        lo, _hi = certificate["t_interval"]
        gap = certificate["estimate"] - claim
        mean_variance = objective_operator is not None and objective_operator.operator == "mean_variance"
        status = "ok"
        detail = ("in-sample optimism is expected; a large gap is recorded as a finding, not a "
                  "verdict")
        if mean_variance:
            rtol = audit.inner.verification.objective_rtol
            if claim < lo - rtol * max(1.0, abs(claim)):
                status = "rejected"
                detail = (f"the claimed mean-variance value {claim:.6g} lies below the independent lower "
                          f"bound {lo:.6g} on the plain expectation: mean plus variance is never below the "
                          "mean, so the claim cannot be this design's mean-variance value")
        elif claim < lo:
            code = "surrogate_overfit" if gap > 0 else "in_sample_pessimism"
            audit.finding(code, f"the claimed in-sample value {claim:.6g} beats the independent estimate "
                                f"{certificate['estimate']:.6g} by {gap:.6g}: the fit sample flattered the design")
        audit.add_check("claim:in_sample_objective", "statistical_certificate", "objective", status,
                        claim=claim, independent_estimate=certificate["estimate"], gap=gap, detail=detail)
    if claims.value_at_risk is not None:
        cvar_certificate = audit.certificates.get("cvar")
        if (cvar_certificate is not None and cvar_certificate.get("status") == "ok"
                and cvar_certificate.get("value_at_risk_interval")):
            claim = float(claims.value_at_risk)
            lo, hi = cvar_certificate["value_at_risk_interval"]
            status = "ok" if lo <= claim <= hi else "rejected"
            audit.add_check("claim:value_at_risk", "statistical_certificate", "objective", status, claim=claim,
                            interval=[lo, hi], detail=f"claimed VaR {claim:.6g} versus bootstrap interval "
                                                     f"[{lo:.6g}, {hi:.6g}]")
        else:
            audit.add_check("claim:value_at_risk", "statistical_certificate", "objective", "not_run",
                            claim=float(claims.value_at_risk),
                            detail="no independent VaR was estimated, so the claim could not be tested")
    cvar_certificate = audit.certificates.get("cvar")
    if claims.cvar is not None and cvar_certificate is not None and cvar_certificate.get("bootstrap_interval"):
        claim = float(claims.cvar)
        lo, hi = cvar_certificate["bootstrap_interval"]
        status = "ok" if lo <= claim <= hi else "rejected"
        audit.add_check("claim:cvar", "statistical_certificate", "objective", status, claim=claim,
                        interval=[lo, hi], detail=f"claimed CVaR {claim:.6g} versus bootstrap interval "
                                                 f"[{lo:.6g}, {hi:.6g}]")
    elif claims.cvar is not None:
        audit.add_check("claim:cvar", "statistical_certificate", "objective", "not_run",
                        claim=float(claims.cvar),
                        detail="no independent CVaR interval was computed, so the claim could not be tested")
    for name, claim in (claims.violation_probability or {}).items():
        certificate = audit.certificates.get(f"chance:{name}") or audit.certificates.get(f"violation:{name}")
        if certificate is None:
            audit.add_check(f"claim:violation_probability:{name}", "statistical_certificate",
                            f"constraint/{name}", "not_run",
                            detail="no independent violation-probability interval exists for this "
                                   "constraint; the claim could not be tested")
            continue
        interval = certificate.get("violation_probability_interval")
        if interval is None:
            audit.add_check(f"claim:violation_probability:{name}", "statistical_certificate", f"constraint/{name}",
                            "not_run", claim=float(claim),
                            detail="the independent interval was withheld: no IID-compatible binomial bound "
                                   "exists for the drawn sample's provenance, so the claim could not be tested")
            continue
        lo, hi = interval
        status = "ok" if lo <= float(claim) <= hi else "rejected"
        audit.add_check(f"claim:violation_probability:{name}", "statistical_certificate", f"constraint/{name}",
                        status, claim=float(claim), interval=[lo, hi],
                        detail=f"claimed violation probability {float(claim):.4g} versus Clopper-Pearson "
                               f"[{lo:.4g}, {hi:.4g}]")


_SCORED_BY = {"worst_case": "worst_case", "expectation": "expected_objective", "cvar": "cvar",
              "mean_variance": "in_sample_objective", "dro_expectation": "dro"}
"""The claim a run must make for an objective scored by each operator: the number its answer stands on.

``mean_variance`` stands on the in-sample value because that is the statistic
the solver minimised (the run's ``expected_objective`` is the plain mean,
checked separately); ``dro_expectation`` stands on a ``dro`` item claim, the
worst value over the ambiguity set.
"""


def _run_checks(audit: _Audit, objective_operator: Any) -> None:
    """A candidate from a solver run: it must have converged, and it must claim what its objective is scored by.

    A run that stopped on a budget, an iteration cap or a timeout describes
    where it stopped, not an answer, so its termination check is ``rejected``
    however true its numbers are. A run that claims nothing for the statistic
    its objective is scored by leaves that statistic untested, which makes the
    audit ``not_assessed`` unless something else refutes the design.
    """
    termination = audit.candidate.termination
    if termination is None:
        return
    converged = termination == "converged"
    audit.add_check("run:termination", "run_record", "design", "ok" if converged else "rejected",
                    termination=termination,
                    detail="the run reports convergence" if converged else
                    f"the run stopped on {termination!r}, not convergence: its design is where it stopped, "
                    "not an answer")
    if not converged:
        audit.finding("run_not_converged", f"the run terminated with {termination!r}")
    operator = objective_operator.operator if objective_operator is not None else None
    field_name = _SCORED_BY.get(operator)
    if field_name is None:
        return
    claims = audit.candidate.claims
    key = f"objective/{audit.objective.name}"
    claimed = (key in getattr(claims, field_name)) if field_name in ("worst_case", "dro") \
        else getattr(claims, field_name) is not None
    if not claimed:
        audit.missing_claims.append(field_name)
        audit.add_check(f"claim:{field_name}", "run_record", key, "not_run",
                        detail=f"the objective is scored {operator!r} and the run claims no {field_name}; the "
                               "independent numbers are measurements with nothing to verify")
        audit.finding("claims_missing", f"the run's result carries no {field_name} claim for {key}")


def _independence_checks(audit: _Audit) -> None:
    """E16C-05: independence is graded, not asserted — the verifier's draws must not be the solver's fit sample.

    The verifier always draws its own cube, but "independent" is only
    demonstrated when the seeds are disjoint: a solver result records the seed
    its optimization samples were drawn under, and a verifier seed equal to one
    of them re-draws the very batch the solver fitted, which makes the audit a
    restatement of the fit, not a test of it. A collision caps the verdict at
    ``inconclusive`` however good the design's numbers look. A candidate with
    no run behind it has no fit sample to collide with; a run that recorded no
    seed has separation the audit cannot check, and says so.
    """
    if audit.candidate.termination is None and not audit.candidate.solver_seeds:
        return
    if not audit.candidate.solver_seeds:
        audit.add_check("sampling:independence", "run_record", "audit", "not_run",
                        detail="the producing run recorded no optimization seed, so separation of the verifier's "
                               "cube from the fit sample could not be checked")
        return
    used = list(audit.options.replicate_seeds())
    clash = sorted(set(audit.candidate.solver_seeds) & set(used))
    if clash:
        audit.add_check("sampling:independence", "run_record", "audit", "inconclusive",
                        solver_seeds=list(audit.candidate.solver_seeds), verifier_seeds=used, collided_seeds=clash,
                        detail="the audit drew under "
                               f"{used}, and the producing run records an optimization seed among them: the "
                               "verifier's sample is the solver's fit sample, which is not a verification")
        audit.finding("solver_sample_seed_reuse",
                      f"verifier seeds {used} collide with the solver's recorded optimization seed {clash}")
    else:
        audit.add_check("sampling:independence", "run_record", "audit", "ok",
                        solver_seeds=list(audit.candidate.solver_seeds), verifier_seeds=used,
                        detail="the audit drew under its own seeds, disjoint from every seed the producing run "
                               "records for its optimization sample")


def _analytical_record(audit: _Audit) -> None:
    analytical = audit.candidate.claims.analytical or {}
    if not analytical:
        audit.certificates["analytical_certificate"] = {"status": "undefined",
                                                        "detail": "the solution carries no analytical certificate"}
        return
    audit.certificates["analytical_certificate"] = {"status": "recorded", "tier": "analytical_certificate",
                                                    "content": _strict(dict(analytical)),
                                                    "detail": "recorded as claimed: a sampler can neither confirm "
                                                              "nor refute a dual or KKT certificate; only the "
                                                              "guard's deterministic certificates check one"}


_UNGRADEABLE_OBJECTIVES = ("dro_expectation",)
"""Objectives these statistics only measure: no check here bounds a DRO contract from above, so the
audit says so with a gap instead of a pass — the guard's own certificates remain the authority for
that contract. Every other operator, mean-variance included, has a bounding routine here (E16C-01)."""

_UNGRADEABLE_CONSTRAINTS = ("dro_expectation",)
"""Constraint contracts bounded from below only: the laws ``_dro_checks`` constructs inside the
ambiguity set refute a violation, but no constructed law bounds the worst over the whole set, so a
DRO constraint that no constructed law broke is measured, not certified."""


def _contract_gaps(audit: _Audit, objective_operator: Any,
                   constraint_operators: Mapping[str, Any]) -> list[dict[str, str]]:
    """The full contract gap list: every gap recorded while running, plus every missed check.

    Runs once, after every check has had its chance to execute. A gap is only ever an
    addition — the verdict can be pulled down by a gap but never pushed up by the absence
    of one — and entries carry a machine-readable ``code`` and, where they bind one item,
    a ``target``.
    """
    gaps = list(audit.gaps)
    seen = {(g["code"], g.get("target")) for g in gaps}

    def add(code: str, message: str, target: str | None = None) -> None:
        if (code, target) in seen:
            return
        seen.add((code, target))
        gap: dict[str, str] = {"code": code, "message": message}
        if target is not None:
            gap["target"] = target
        gaps.append(gap)

    operator = objective_operator.operator if objective_operator is not None else None
    if operator in _UNGRADEABLE_OBJECTIVES:
        add("operator_not_gradeable",
            f"the objective is scored {operator!r}: this verifier records its sample statistics but does "
            "not bound that contract, so no passing verdict can stand on it",
            f"objective/{audit.objective.name}")
    for c in audit.inner.constraints:
        constraint_operator = constraint_operators.get(c.name)
        if constraint_operator is not None and constraint_operator.operator in _UNGRADEABLE_CONSTRAINTS:
            add("operator_not_gradeable",
                f"constraint {c.name!r} is scored {constraint_operator.operator!r}: the laws this verifier "
                "constructs inside the ambiguity set bound its violation from below only, so a breach it did "
                "not find is measured, not certified",
                f"constraint/{c.name}")
    if audit.needs_law and not audit.cube_drawn:
        add("sampling_skipped", "the contract needs sampling and no independent cube was drawn; the "
                                "sampled checks did not run")
    by_id = {c["id"]: c for c in audit.checks}
    claims = audit.candidate.claims
    for field_name, check_id in (("expected_objective", "claim:expected_objective"),
                                 ("in_sample_objective", "claim:in_sample_objective"),
                                 ("cvar", "claim:cvar"), ("value_at_risk", "claim:value_at_risk")):
        if getattr(claims, field_name) is not None \
                and by_id.get(check_id, {}).get("status") == "not_run":
            add("claim_untestable", f"the solution claims {field_name} but no independent certificate "
                                    "could test the claim", check_id)
    for name in claims.violation_probability:
        if by_id.get(f"claim:violation_probability:{name}", {}).get("status") == "not_run":
            add("claim_untestable", f"the solution claims a violation probability for constraint {name!r} "
                                    "but no independent interval exists to test it",
                f"claim:violation_probability:{name}")
    items = {f"objective/{audit.objective.name}": objective_operator,
             **{f"constraint/{c.name}": constraint_operators.get(c.name) for c in audit.inner.constraints}}
    for key in claims.worst_case:
        if key not in items or items[key] is not None:
            continue  # an operator-driven check records its own operator_not_graded gap
        if by_id.get(f"worst_case:{key}", {}).get("status") == "not_run":
            add("claim_untestable", f"the claimed worst case for {key} could not be checked: no search ran",
                f"worst_case:{key}")
    return gaps


def _decide(audit: _Audit) -> str:
    """The fail-closed verdict: a pass needs decisive passing evidence and an empty contract gap list.

    Refutation outranks everything; nothing decisive means ``not_assessed``, never acquittal;
    an unclaimed statistic or an open contract gap caps the verdict at ``inconclusive``, so a
    verdict is never stronger than the evidence or the contract behind it.
    """
    decisive = [c for c in audit.checks if c["status"] not in ("not_run", "undefined", "recorded")]
    statuses = [c["status"] for c in decisive]
    if "falsified" in statuses:
        return "falsified"
    if "rejected" in statuses:
        return "rejected"
    if not any(_is_evidence(c) for c in decisive):
        return "not_assessed"
    if audit.missing_claims:
        return "not_assessed"
    if audit.gaps:
        return "inconclusive"
    if "inconclusive" in statuses:
        return "inconclusive"
    return "qualified"


def _finish(audit: _Audit, status: str, started: float, sampling: Mapping[str, Any]) -> StatisticalVerificationReport:
    claims = audit.candidate.claims
    sampling = {"n_samples": 0, "method": audit.options.method, "seed": audit.options.seed,
                "provenance": audit.options.provenance, "rqmc_replicates": audit.options.rqmc_replicates,
                "replicate_seeds": list(audit.options.replicate_seeds()) if audit.options.rqmc_replicates else None,
                "cube_digest": getattr(audit, "cube_digest", None),
                "cube_status": "ok" if hasattr(audit, "cube_digest") else "not_run",
                "simulator_evaluations": audit.evaluations, "evaluation_failures": audit.failures,
                "independence": "the verifier drew its own cube; no solver sample, surrogate or fit state was "
                                "read", **dict(sampling)}
    sampling["simulator_evaluations"] = audit.evaluations
    sampling["evaluation_failures"] = audit.failures
    if status in ("falsified", "rejected"):
        tier = "FALSIFIED"
    elif status == "qualified":
        tier = "STATISTICAL_BOUND" if any(c["status"] == "ok" and c["tier"] == "statistical_certificate"
                                          for c in audit.checks) else "EMPIRICAL_CHECK"
    else:
        tier = "UNVERIFIED"
    contract = {"status": {"qualified": "satisfied", "falsified": "refuted", "rejected": "refuted",
                           "not_assessed": "not_assessed"}.get(status, "incomplete"),
                "pass_admissible": status == "qualified", "gaps": [dict(g) for g in audit.gaps]}
    try:
        x = dict(audit.candidate.x)
    except Exception:  # noqa: BLE001 - a report must always be writable, never a reason to lose the verdict
        x = {}
    return StatisticalVerificationReport(
        status=status, problem_digest=audit.up.problem_digest(), digest=audit.up.digest(),
        solver_id=audit.candidate.solver_id, x=x,
        options=_strict({"n_samples": audit.options.n_samples, "method": audit.options.method,
                         "seed": audit.options.seed, "confidence": audit.options.confidence,
                         "bootstrap_replicates": audit.options.bootstrap_replicates,
                         "cvar_alpha": audit.options.cvar_alpha,
                         "value_range": list(audit.options.value_range) if audit.options.value_range else None,
                         "adversarial_samples": audit.options.adversarial_samples,
                         "traces_max": audit.options.traces_max, "scramble": bool(audit.options.scramble),
                         "rqmc_replicates": audit.options.rqmc_replicates}),
        sampling=dict(sampling), checks=tuple(audit.checks), certificates=audit.certificates,
        traces=tuple(audit.traces), findings=tuple(audit.findings),
        claims=_strict({"expected_objective": claims.expected_objective, "in_sample_objective":
                        claims.in_sample_objective, "cvar": claims.cvar, "value_at_risk": claims.value_at_risk,
                        "worst_case": dict(claims.worst_case),
                        "scenarios": {k: dict(v) for k, v in claims.scenarios.items()},
                        "termination": audit.candidate.termination,
                        "violation_probability": dict(claims.violation_probability),
                        "dro": dict(claims.dro),
                        "analytical": dict(claims.analytical),
                        "status": "ok" if any(getattr(claims, f.name) not in (None, {}, ())
                                              for f in _CLAIM_FIELDS) else "not_run"}),
        wall_time_s=time.perf_counter() - started, certificate_tier=tier, contract=contract)
