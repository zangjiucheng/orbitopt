"""E16C-02: the fail-closed verification contract — no missing evidence can read as a pass.

Every test here tries to make the verifier *pass* something it has no evidence
for: an unsupported operator, a check that never ran, a corrupted claim, a
non-finite evaluation, a sampler or audit crash, a tampered artifact. The
contract says the only admissible answers are ``falsified``/``rejected`` with
evidence, or a non-passing verdict with a structured gap saying what is missing.
The contract is asserted at three layers: the schema, the writer and the reader.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import warnings
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.optimization import (  # noqa: E402
    CERTIFICATE_TIERS,
    CandidateSolution,
    Constraint,
    Objective,
    OptimizationProblem,
    Parameter,
    SolutionClaims,
    StatisticalOptions,
    Variable,
    read_verification_artifact,
    verification_contract_errors,
    verify_solution,
)
from orbitopt.optimization import statistical_verification as sv  # noqa: E402
from orbitopt.optimization.uncertainty import (  # noqa: E402
    AmbiguitySet,
    Distribution,
    Operator,
    UncertainParameter,
    UncertainProblem,
    UncertaintyModel,
    UncertaintySet,
    validate_uncertain_problem,
)

NORMAL = Distribution("normal", mean=3.0, sd=2.0)
QUICK = StatisticalOptions(n_samples=512, seed=20261202)
PASSING = ("qualified",)  # the single verdict the contract must never hand out without evidence


def loss_problem(constraints=()) -> OptimizationProblem:
    return OptimizationProblem(
        id="e16c-02-loss", title="quadratic loss under uncertain demand",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
        parameters=(Parameter("d", 3.0, "t", "demand"),),
        objectives=(Objective("cost", "(x - d)**2", unit="t**2"),),
        constraints=tuple(constraints))


def law_wrapper(objective="expectation", constraint_operators=(), dist=NORMAL,
                objective_name="cost", constraints=()) -> UncertainProblem:
    wrapper = UncertainProblem(
        loss_problem(constraints),
        UncertaintyModel(parameters=(UncertainParameter("d", dist),),
                         objective_operators=() if objective is None
                         else (Operator(objective_name, objective),),
                         constraint_operators=tuple(constraint_operators)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def dro_objective_wrapper() -> UncertainProblem:
    """A DRO-scored objective: the laws inside its set bound it from below only, so the
    contract records the missing bound as a gap and no pass can stand on it."""
    moment = AmbiguitySet("mom", "moment", ("d",), mean=(3.0,), mean_radius=0.6)
    wrapper = UncertainProblem(loss_problem(), UncertaintyModel(
        parameters=(UncertainParameter("d", NORMAL),), ambiguity_sets=(moment,),
        objective_operators=(Operator("cost", "dro_expectation", ambiguity=moment.name),)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def two_axis_problem(constraints=()) -> OptimizationProblem:
    return OptimizationProblem(
        id="e16c-02-box", title="robust linear",
        variables=(Variable("x1", lower=0.0, upper=4.0), Variable("x2", lower=0.0, upper=6.0)),
        parameters=(Parameter("a1", 1.0, "", ""), Parameter("a2", 1.0, "", "")),
        objectives=(Objective("cost", "a1 * x1 + a2 * x2"),),
        constraints=tuple(constraints))


BOX = UncertaintySet("box", "interval", ("a1", "a2"), lower=(0.8, 0.8), upper=(1.2, 1.2))
# a norm-budget l2 set *with* a budget is valid IR that the verifier has no adversary for
BUDGET_NO_ADVERSARY = UncertaintySet("nb", "norm-budget", ("a1", "a2"),
                                     center=(1.0, 1.0), radius=0.5, norm="l2", gamma=1)


def box_wrapper(objective="worst_case", box=BOX, constraints=()) -> UncertainProblem:
    wrapper = UncertainProblem(
        two_axis_problem(constraints),
        UncertaintyModel(parameters=(UncertainParameter("a1"), UncertainParameter("a2")), sets=(box,),
                         objective_operators=(Operator("cost", objective, **({"set": box.name} if box else {})),)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def design(**x) -> CandidateSolution:
    return CandidateSolution(x=dict(x), solver_id="e16c-02")


def gap_codes(report) -> list[str]:
    return [g["code"] for g in report.contract["gaps"]]


def check(report, check_id: str) -> dict:
    return next(c for c in report.checks if c["id"] == check_id)


class TestUnsupportedSpecs:
    """A contract the verifier cannot grade is evidence of nothing, so it never passes."""

    def test_dro_objective_never_qualifies(self):
        # E16C-01 audits a DRO objective, but the laws it builds inside the set bound it
        # from below: a claim no constructed law beat is measured, never certified
        report = verify_solution(dro_objective_wrapper(), design(x=3.0), options=QUICK)
        assert report.status == "inconclusive" and report.status not in PASSING
        assert report.certificate_tier == "UNVERIFIED"
        assert report.contract["status"] == "incomplete" and not report.contract["pass_admissible"]
        assert "operator_not_gradeable" in gap_codes(report)

    def test_ungradeable_constraint_contract_never_qualifies(self):
        # a DRO constraint no constructed law broke is the same missing evidence on the
        # constraint side: the audit records it as a gap instead of reading it as satisfied
        moment = AmbiguitySet("mom", "moment", ("d",), mean=(3.0,), mean_radius=0.6)
        wrapper = UncertainProblem(
            loss_problem((Constraint("buf", "d - x", ">=", 0.0),)),
            UncertaintyModel(parameters=(UncertainParameter("d", NORMAL),), ambiguity_sets=(moment,),
                             objective_operators=(Operator("cost", "expectation"),),
                             constraint_operators=(Operator("buf", "dro_expectation", ambiguity=moment.name),)))
        assert validate_uncertain_problem(wrapper) == []
        report = verify_solution(wrapper, design(x=-20.0), options=QUICK)
        assert report.status not in PASSING
        assert "operator_not_gradeable" in gap_codes(report)
        assert report.certificate_tier == "UNVERIFIED"


class TestSkippedChecks:
    """A check that could not run is recorded, gapped and caps the verdict."""

    def test_worst_case_without_an_adversary_is_not_acquittal(self):
        wrapper = box_wrapper(box=BUDGET_NO_ADVERSARY, constraints=(Constraint("cap", "4 - x1", ">=", 0.0),))
        report = verify_solution(wrapper, design(x1=1.0, x2=1.0), options=QUICK)
        assert report.status == "inconclusive" and report.status not in PASSING
        assert "operator_not_graded" in gap_codes(report)
        assert check(report, "worst_case:objective/cost")["status"] == "not_run"
        assert report.certificate_tier == "UNVERIFIED"

    def test_sampler_breakage_is_a_gap_not_a_pass(self, monkeypatch):
        def broken(up):
            raise RuntimeError("the sampler died")
        monkeypatch.setattr(sv, "_Law", broken)
        wrapper = law_wrapper(constraints=(Constraint("cap", "x - 1", ">=", 0.0),))
        report = verify_solution(wrapper, design(x=3.0), options=QUICK)
        assert report.status not in PASSING
        assert "sampling_skipped" in gap_codes(report)
        assert report.sampling["cube_status"] == "not_run"
        assert any(f["code"] == "sampling_unavailable" for f in report.findings)

    def test_coverage_bookkeeping_alone_is_not_a_pass(self):
        # every real check is not_run: the coverage check only says a routine exists,
        # so the audit has assessed nothing and must say so
        report = verify_solution(box_wrapper(), design(x1=1.0, x2=1.0), options=QUICK)
        assert check(report, "worst_case:objective/cost")["status"] == "not_run"
        assert check(report, "coverage:objective/cost")["status"] == "ok"
        assert report.status == "not_assessed" and report.certificate_tier == "UNVERIFIED"

    def test_reader_refuses_a_pass_standing_on_coverage_alone(self):
        document = verify_solution(box_wrapper(), design(x1=1.0, x2=1.0), options=QUICK).to_dict()
        document["status"] = "qualified"
        document["certificate_tier"] = "EMPIRICAL_CHECK"
        document["contract"] = {"status": "satisfied", "pass_admissible": True, "gaps": []}
        errors = verification_contract_errors(document)
        assert any(e["field"] == "checks" for e in errors)


class TestCorruptedEvidence:
    """Corrupt or unusable evidence degrades the verdict, never upgrades it."""

    def test_non_finite_claim_downgrades_an_otherwise_passing_run(self):
        wrapper = law_wrapper()
        clean = verify_solution(wrapper, CandidateSolution(
            x={"x": 3.0}, solver_id="t", claims=SolutionClaims(expected_objective=4.0)), options=QUICK)
        assert clean.status == "qualified", "the sound baseline: this exact run must be a pass"
        report = verify_solution(wrapper, CandidateSolution(
            x={"x": 3.0}, solver_id="t",
            claims=SolutionClaims(expected_objective=4.0, cvar=float("nan"))), options=QUICK)
        assert report.status == "inconclusive" and report.status not in PASSING
        assert "claims_corrupted" in gap_codes(report)
        assert report.claims["cvar"] is None, "the corrupted claim is dropped, not silently trusted"

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_non_finite_var_and_dro_claims_are_gapped_not_graded(self, bad):
        # a non-finite VaR used to reach the claim check and come back `rejected` with a null claim
        options = dataclasses.replace(QUICK, cvar_alpha=0.9)
        report = verify_solution(law_wrapper(), CandidateSolution(
            x={"x": 3.0}, solver_id="t", claims=SolutionClaims(expected_objective=4.0, value_at_risk=bad)),
            options=options)
        assert report.status == "inconclusive" and "claims_corrupted" in gap_codes(report)
        assert report.claims["value_at_risk"] is None
        assert all(c["id"] != "claim:value_at_risk" for c in report.checks)
        dro = verify_solution(dro_objective_wrapper(), CandidateSolution(
            x={"x": 3.0}, solver_id="t", claims=SolutionClaims(dro={"objective/cost": bad})), options=QUICK)
        assert "claims_corrupted" in gap_codes(dro) and dro.claims["dro"] == {}

    def test_non_finite_evaluation_falsifies_instead_of_qualifying(self):
        problem = OptimizationProblem(
            id="e16c-02-overflow", title="objective that overflows",
            variables=(Variable("x", lower=-20.0, upper=40.0),),
            parameters=(Parameter("d", 3.0, "", ""),),
            objectives=(Objective("cost", "1e308 * d"),))
        wrapper = UncertainProblem(problem, UncertaintyModel(
            parameters=(UncertainParameter("d", Distribution("uniform", lower=1.0, upper=5.0)),),
            objective_operators=(Operator("cost", "expectation"),)))
        assert validate_uncertain_problem(wrapper) == []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = verify_solution(wrapper, design(x=3.0), options=QUICK)
        assert report.status == "falsified" and report.certificate_tier == "FALSIFIED"
        assert report.contract["status"] == "refuted"
        assert report.traces, "a refutation without a trace is a guess"
        assert report.sampling["evaluation_failures"] > 0

    def test_unhandled_audit_crash_cannot_acquit(self, monkeypatch):
        def broken(*args, **kwargs):
            raise RuntimeError("boom")
        monkeypatch.setattr(sv, "_run_audit", broken)
        report = verify_solution(law_wrapper(), design(x=3.0), options=QUICK)
        assert report.status == "not_assessed"
        assert report.certificate_tier == "UNVERIFIED"
        assert "internal_failure" in gap_codes(report)


class TestCertificateTiers:
    """The tier states how strong a pass is; a recorded analysis is not a certificate."""

    def test_pass_with_statistical_certificate_is_bound_tier(self):
        report = verify_solution(law_wrapper(), CandidateSolution(
            x={"x": 3.0}, solver_id="t", claims=SolutionClaims(expected_objective=4.0)), options=QUICK)
        assert report.status == "qualified"
        assert report.certificate_tier == "STATISTICAL_BOUND"

    def test_pass_without_a_certificate_is_empirical_tier(self):
        wrapper = box_wrapper(constraints=(Constraint("cap", "4 - x1", ">=", 0.0),))
        report = verify_solution(wrapper, design(x1=1.0, x2=1.0), options=QUICK)
        assert report.status == "qualified"
        assert report.certificate_tier == "EMPIRICAL_CHECK"

    def test_inconclusive_and_not_assessed_never_claim_a_tier(self):
        wrapper = box_wrapper(box=BUDGET_NO_ADVERSARY, constraints=(Constraint("cap", "4 - x1", ">=", 0.0),))
        report = verify_solution(wrapper, design(x1=1.0, x2=1.0), options=QUICK)
        assert report.status == "inconclusive" and report.certificate_tier == "UNVERIFIED"
        assert report.certificate_tier in CERTIFICATE_TIERS

    def test_contract_block_accompanies_every_verdict(self):
        report = verify_solution(law_wrapper(), design(x=3.0), options=QUICK)
        contract = report.to_dict()["contract"]
        assert set(contract) == {"status", "pass_admissible", "gaps"}
        assert contract["status"] in ("satisfied", "incomplete", "refuted", "not_assessed")


class TestContractEnforcement:
    """The schema, the writer and the reader all enforce the contract."""

    def test_roundtrip_survives_the_contract_assertions(self, tmp_path):
        report = verify_solution(law_wrapper(), CandidateSolution(
            x={"x": 3.0}, solver_id="t", claims=SolutionClaims(expected_objective=4.0)), options=QUICK)
        path = tmp_path / "audit.json"
        report.write_artifact(path)
        document = read_verification_artifact(path)
        assert document["status"] == "qualified"
        assert document["certificate_tier"] == "STATISTICAL_BOUND"
        assert verification_contract_errors(document) == []

    def test_a_tampered_pass_is_refused_by_the_writer(self, tmp_path):
        report = verify_solution(dro_objective_wrapper(), design(x=3.0), options=QUICK)
        assert report.status == "inconclusive"
        forged = dataclasses.replace(report, status="qualified")
        with pytest.raises(ValueError, match="contract"):
            forged.write_artifact(tmp_path / "forged.json")
        assert not (tmp_path / "forged.json").exists()

    def test_reader_refuses_a_document_that_claims_a_bare_pass(self, tmp_path):
        report = verify_solution(law_wrapper(), CandidateSolution(
            x={"x": 3.0}, solver_id="t", claims=SolutionClaims(expected_objective=4.0)), options=QUICK)
        document = report.to_dict()
        document["contract"]["gaps"] = [{"code": "sampling_skipped",
                                         "message": "injected", "target": None}]
        path = tmp_path / "injected.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(ValueError, match="contract"):
            read_verification_artifact(path)

    def test_a_falsification_relabelled_as_a_pass_is_caught(self):
        problem = OptimizationProblem(
            id="e16c-02-overflow", title="objective that overflows",
            variables=(Variable("x", lower=-20.0, upper=40.0),),
            parameters=(Parameter("d", 3.0, "", ""),),
            objectives=(Objective("cost", "1e308 * d"),))
        wrapper = UncertainProblem(problem, UncertaintyModel(
            parameters=(UncertainParameter("d", Distribution("uniform", lower=1.0, upper=5.0)),),
            objective_operators=(Operator("cost", "expectation"),)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = verify_solution(wrapper, design(x=3.0), options=QUICK)
        assert report.status == "falsified"
        document = report.to_dict()
        document["status"] = "qualified"
        document["certificate_tier"] = "STATISTICAL_BOUND"
        document["contract"] = {"status": "satisfied", "pass_admissible": True, "gaps": []}
        errors = verification_contract_errors(document)
        assert errors and any(e["field"] == "checks" for e in errors)

    def test_legacy_1_0_artifacts_still_read(self):
        fixture = REPO / "tests" / "fixtures" / "statistical-verification-1.0-legacy.json"
        document = read_verification_artifact(fixture)
        assert document["schemaVersion"] == "1.0"
        assert document["format"] == "orbitopt-statistical-verification-1.0"
        assert "certificate_tier" not in document, "legacy artifacts predate the tier field"


class TestStrictJson:
    """Artifacts are RFC 8259 strict JSON with typed status fields."""

    def test_written_text_contains_no_json_nonliterals(self, tmp_path):
        report = verify_solution(law_wrapper(), design(x=3.0), options=QUICK)
        text = (report.write_artifact(tmp_path / "audit.json"),)[0]
        raw = (tmp_path / "audit.json").read_text(encoding="utf-8")
        for token in ("NaN", "Infinity", "-Infinity"):
            assert token not in raw
        assert isinstance(raw, str) and json.loads(raw)["status"] == "qualified"

    def test_reader_refuses_bare_nan_tokens(self, tmp_path):
        path = tmp_path / "broken.json"
        path.write_text('{"schemaVersion": "1.1", "status": NaN}', encoding="utf-8")
        with pytest.raises(ValueError):
            read_verification_artifact(path)

    def test_reader_refuses_an_unknown_verdict_token(self, tmp_path):
        report = verify_solution(law_wrapper(), design(x=3.0), options=QUICK)
        document = report.to_dict()
        document["status"] = "probably-fine"
        path = tmp_path / "unknown.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(ValueError):
            read_verification_artifact(path)
