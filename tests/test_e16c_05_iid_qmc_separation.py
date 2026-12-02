"""E16C-05: strict separation of IID Monte Carlo from QMC/LHS in statistical verification.

An interval is only as honest as the assumption behind it: Clopper-Pearson is an
exact i.i.d. binomial statement, a bootstrap or Student-t or Hoeffding interval
is an i.i.d. statement, and none of them holds over Sobol rows or Latin-
hypercube strata. These tests check the separation is enforced where it must be:
at the provenance tag of the batch, at every certificate that consumes it, and
at the seed the audit draws under. A QMC or LHS audit records point estimates,
withholds every i.i.d. interval with a finding, downgrades the certificate to a
measurement and never returns ``qualified``; a randomized-QMC audit earns its
expectation interval from independently scrambled replicates — validated here
against an analytically known integral — and a verifier that collides with the
solver's recorded optimization seed is stopped by its own independence check.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.uncertainty import (  # noqa: E402
    SAMPLING_PROVENANCES, SamplingContractError, UncertaintyError, iid_compatible, provenance_of, require_iid,
    require_rqmc, rqmc_compatible, unit_cube)

from orbitopt.optimization import (  # noqa: E402
    CandidateSolution, Objective, OptimizationProblem, Parameter, SolutionClaims, StatisticalOptions, Variable,
    candidate_from_result, read_verification_artifact, verify_solution)
from orbitopt.optimization.uncertainty import (  # noqa: E402
    Distribution, Operator, UncertainParameter, UncertainProblem, UncertaintyModel, validate_uncertain_problem)

NORMAL = Distribution("normal", mean=3.0, sd=2.0)


def loss_wrapper() -> UncertainProblem:
    """``min_x (x - d)**2`` under ``d ~ N(3, 2)``: the expectation is exactly ``(x - 3)^2 + 4``."""
    problem = OptimizationProblem(
        id="e16c-05-loss", title="Quadratic loss under uncertain demand",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
        parameters=(Parameter("d", 1.0, "t", "demand"),),
        objectives=(Objective("cost", "(x - d)**2", unit="t**2"),))
    wrapper = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", NORMAL),), objective_operators=(Operator("cost", "expectation"),)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def candidate(x: float, **claim_fields) -> CandidateSolution:
    return CandidateSolution(x={"x": x}, solver_id="test", claims=SolutionClaims(**claim_fields))


def check(report, check_id: str) -> dict:
    return next(c for c in report.checks if c["id"] == check_id)


def finding_codes(report) -> list[str]:
    return [f["code"] for f in report.findings]


def solver_result(seed: int | None) -> dict:
    """A dict-form solver result for the loss problem at x = 3, recording one optimization seed."""
    evidence = [] if seed is None else [{"kind": "run_record", "data": {"seed": seed, "samples": 128}}]
    return {"x": {"x": 3.0}, "solver_id": "saa", "termination": "converged", "expected_objective": 4.0,
            "objective_values": {"cost": 4.0}, "constraint_residuals": {}, "evidence": evidence}


class TestProvenance:
    def test_every_kernel_method_maps_to_its_provenance(self):
        assert provenance_of("monte-carlo") == "IID"
        assert provenance_of("latin-hypercube") == "LHS"
        assert provenance_of("sobol") == "RANDOMIZED_QMC"
        assert provenance_of("sobol", scramble=False) == "QMC_SOBOL"
        assert set(SAMPLING_PROVENANCES) == {provenance_of(m, s) for m, s in
                                            [("monte-carlo", True), ("latin-hypercube", True), ("sobol", True),
                                             ("sobol", False)]}
        with pytest.raises(UncertaintyError):
            provenance_of("halton")

    def test_only_iid_earns_iid_bounds_and_only_riqmc_earns_replicates(self):
        assert iid_compatible("IID") and rqmc_compatible("RANDOMIZED_QMC")
        for other in ("QMC_SOBOL", "RANDOMIZED_QMC", "LHS"):
            assert not iid_compatible(other)
        require_iid("IID", "Clopper-Pearson")
        require_rqmc("RANDOMIZED_QMC", "replicate standard error")
        for provenance in ("QMC_SOBOL", "LHS"):
            with pytest.raises(SamplingContractError, match="independent, identically distributed"):
                require_iid(provenance, "Clopper-Pearson")
        with pytest.raises(SamplingContractError, match="no scramble to randomize over"):
            require_rqmc("QMC_SOBOL", "replicate standard error")
        assert issubclass(SamplingContractError, UncertaintyError)

    def test_the_sobol_variant_selects_the_provenance_at_the_kernel(self):
        scrambled = unit_cube(16, 2, seed=7, method="sobol")
        deterministic = unit_cube(16, 2, seed=7, method="sobol", scramble=False)
        import numpy as np
        assert np.array_equal(deterministic, unit_cube(16, 2, seed=7, method="sobol", scramble=False))
        assert not np.array_equal(scrambled, deterministic), ("scrambling is a randomization: the same seed under "
                                                              "scramble=True and scramble=False is two batches")
        assert ((deterministic > 0.0) & (deterministic < 1.0)).all()


class TestOptionsContract:
    def test_provenance_is_derived_from_the_options_never_declared(self):
        assert StatisticalOptions(method="monte-carlo").provenance == "IID"
        assert StatisticalOptions(method="sobol").provenance == "RANDOMIZED_QMC"
        assert StatisticalOptions(method="sobol", scramble=False).provenance == "QMC_SOBOL"
        assert StatisticalOptions(method="latin-hypercube").provenance == "LHS"

    def test_replicates_on_a_non_riqmc_batch_are_a_contract_violation(self):
        with pytest.raises(ValueError, match="randomized-QMC"):
            StatisticalOptions(method="sobol", scramble=False, rqmc_replicates=4)
        with pytest.raises(ValueError, match="randomized-QMC"):
            StatisticalOptions(method="monte-carlo", rqmc_replicates=4)
        with pytest.raises(ValueError, match="replicate count"):
            StatisticalOptions(method="sobol", rqmc_replicates=1)

    def test_scramble_false_only_describes_the_sobol_method(self):
        with pytest.raises(ValueError, match="sobol"):
            StatisticalOptions(method="latin-hypercube", scramble=False)

    def test_replicate_seeds_are_one_prime_stride_apart(self):
        seeds = StatisticalOptions(method="sobol", seed=100, rqmc_replicates=3).replicate_seeds()
        assert seeds == (100, 100 + 104729, 100 + 2 * 104729)
        assert StatisticalOptions(method="sobol").replicate_seeds() == (20261201,)


class TestFailClosedDowngrade:
    """An IID-only certificate over a non-i.i.d. batch is withheld and downgraded, never silently applied."""

    @pytest.mark.parametrize("options", [
        pytest.param(StatisticalOptions(n_samples=256, method="sobol"), id="randomized-qmc-no-replicates"),
        pytest.param(StatisticalOptions(n_samples=256, method="sobol", scramble=False), id="deterministic-sobol"),
        pytest.param(StatisticalOptions(n_samples=256, method="latin-hypercube"), id="latin-hypercube"),
    ])
    def test_qmc_and_lhs_audits_never_qualify_and_issue_no_iid_interval(self, options):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0), options=options)
        assert report.status == "inconclusive", "a non-IID batch cannot certify; fail-closed means inconclusive"
        feasibility = report.certificates["feasibility_probability"]
        assert feasibility["status"] == "undefined" and feasibility["clopper_pearson"] is None
        assert feasibility["tier_downgrade"] == "measurement_only"
        assert feasibility["estimate"] == pytest.approx(1.0), "the point estimate survives: scrambled Sobol is unbiased"
        expectation = report.certificates["expected_objective"]
        assert expectation["status"] == "undefined" and expectation["t_interval"] is None
        assert expectation["tier_downgrade"] == "measurement_only"
        assert "iid_bound_provenance_incompatible" in finding_codes(report)
        assert check(report, "feasibility")["status"] == "inconclusive"
        assert check(report, "claim:expected_objective")["status"] == "not_run", "a withheld interval tests nothing"
        assert report.sampling["provenance"] == options.provenance

    @pytest.mark.parametrize("method", ["sobol", "latin-hypercube"])
    def test_dro_mean_shift_laws_take_no_iid_interval_from_a_non_iid_batch(self, method):
        """The mean-shift laws refute a DRO claim with Student-t bounds, an i.i.d. statement: a QMC or
        LHS batch must not supply them, even though the same claim is refuted under Monte Carlo."""
        from orbitopt.optimization.uncertainty import AmbiguitySet
        moment = AmbiguitySet("mom", "moment", ("d",), mean=(3.0,), mean_radius=0.6)
        base = loss_wrapper()
        wrapper = UncertainProblem(base.problem, UncertaintyModel(
            parameters=(UncertainParameter("d", NORMAL),), ambiguity_sets=(moment,),
            objective_operators=(Operator("cost", "dro_expectation", ambiguity=moment.name),)))
        assert validate_uncertain_problem(wrapper) == []
        low_claim = candidate(3.0, dro={"objective/cost": 1.0})
        iid = verify_solution(wrapper, low_claim, options=StatisticalOptions(n_samples=512, seed=20261202))
        assert check(iid, "dro:objective/cost")["status"] == "falsified", "the sound baseline: IID refutes it"
        report = verify_solution(wrapper, low_claim,
                                 options=StatisticalOptions(n_samples=512, seed=20261202, method=method))
        assert check(report, "dro:objective/cost")["status"] == "not_run"
        assert "i.i.d." in check(report, "dro:objective/cost")["detail"]
        assert report.status != "qualified"

    def test_report_is_still_a_schema_valid_artifact_after_the_downgrade(self, tmp_path):
        report = verify_solution(loss_wrapper(), candidate(3.0),
                                 options=StatisticalOptions(n_samples=64, method="sobol"))
        report.write_artifact(tmp_path / "audit.json")
        document = read_verification_artifact(tmp_path / "audit.json")
        assert document["sampling"]["provenance"] == "RANDOMIZED_QMC"
        assert document["options"]["rqmc_replicates"] == 0 and document["options"]["scramble"] is True


class TestRiqmcReplicateEstimation:
    def test_replicate_interval_covers_the_analytical_integral(self):
        """``E[(3 - d)^2] = 4`` exactly under ``d ~ N(3, 2)``; four scrambled replicates must say so."""
        options = StatisticalOptions(n_samples=256, method="sobol", seed=4242, rqmc_replicates=4)
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0), options=options)
        certificate = report.certificates["expected_objective"]
        assert certificate["status"] == "ok" and certificate["replicates"] == 4
        assert certificate["provenance"] == "RANDOMIZED_QMC" and certificate["n"] == 1024
        assert certificate["replicate_seeds"] == [4242 + 104729 * r for r in range(4)]
        assert certificate["bootstrap_status"] == "undefined", "the bootstrap stays IID-only even here"
        assert abs(certificate["estimate"] - 4.0) < 0.1
        assert certificate["t_interval"][0] <= 4.0 <= certificate["t_interval"][1]
        assert check(report, "expectation:objective")["status"] == "ok"
        assert check(report, "claim:expected_objective")["status"] == "ok"
        assert check(report, "feasibility")["status"] == "inconclusive", ("the expectation is certified by RQMC; "
                                                                          "the violation probability still has no "
                                                                          "binomial interval without IID draws")
        assert report.status == "inconclusive"

    def test_replicate_error_beats_the_iid_interval_at_the_same_budget(self):
        """A scrambled Sobol rule integrates a smooth integrand far tighter than IID rows at equal spend."""
        rqmc = verify_solution(loss_wrapper(), candidate(3.0),
                               options=StatisticalOptions(n_samples=256, method="sobol", seed=4242,
                                                          rqmc_replicates=4))
        iid = verify_solution(loss_wrapper(), candidate(3.0),
                              options=StatisticalOptions(n_samples=1024, seed=4242))
        rqmc_lo, rqmc_hi = rqmc.certificates["expected_objective"]["t_interval"]
        iid_lo, iid_hi = iid.certificates["expected_objective"]["t_interval"]
        assert rqmc_hi - rqmc_lo < iid_hi - iid_lo


class TestSeedSeparation:
    def test_solver_seeds_are_read_from_the_result_evidence(self):
        cand = candidate_from_result(solver_result(424242), loss_wrapper())
        assert cand.solver_seeds == (424242,)
        assert candidate_from_result(solver_result(None), loss_wrapper()).solver_seeds == ()

    def test_a_verifier_seed_colliding_with_the_solver_seed_is_not_a_verification(self):
        report = verify_solution(loss_wrapper(), solver_result(424242),
                                 options=StatisticalOptions(n_samples=256, seed=424242))
        assert report.status == "inconclusive"
        assert "solver_sample_seed_reuse" in finding_codes(report)
        clash = check(report, "sampling:independence")
        assert clash["status"] == "inconclusive" and clash["collided_seeds"] == [424242]

    def test_a_disjoint_verifier_seed_proves_separation_and_qualifies(self):
        report = verify_solution(loss_wrapper(), solver_result(424242),
                                 options=StatisticalOptions(n_samples=512, seed=20261201))
        assert check(report, "sampling:independence")["status"] == "ok"
        assert report.status == "qualified"

    def test_a_replicate_seed_may_collide_even_when_the_base_does_not(self):
        report = verify_solution(loss_wrapper(), solver_result(100 + 104729),
                                 options=StatisticalOptions(n_samples=64, method="sobol", seed=100,
                                                            rqmc_replicates=2))
        assert check(report, "sampling:independence")["status"] == "inconclusive"
        assert "solver_sample_seed_reuse" in finding_codes(report)

    def test_a_run_that_recorded_no_seed_reports_the_gap_and_still_grades_the_design(self):
        report = verify_solution(loss_wrapper(), solver_result(None), options=StatisticalOptions(n_samples=512))
        assert check(report, "sampling:independence")["status"] == "not_run"
        assert report.status == "qualified", "no seed on record is no collision detected; the gap is disclosed"

    def test_a_bare_design_has_no_fit_sample_to_collide_with(self):
        report = verify_solution(loss_wrapper(), candidate(3.0, expected_objective=4.0),
                                 options=StatisticalOptions(n_samples=256, seed=1))
        assert all(c["id"] != "sampling:independence" for c in report.checks)
