"""E16C-06: the certification boundary of a DRO answer is declared, enforced and independently checked.

Every exactness word a DRO certificate says about itself is held against what
the model actually allows here: a value on the atoms of a reference law is exact
*on those atoms*, and that is all; an exact bound over the continuum is the
two-point chord of a first-moment set confined to a declared support whose ends
the grid carried, recomputed by hand below; anything else is an approximate
bound with its slack stated or no claim at all. The verifier is then attacked in
both directions: a forged exact scope over a continuous law must be refuted, and
so must an honest-looking grid value whose support the solver never carried —
the chord law on the support ends is a member of the set, and it scores worse.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.optimization import (  # noqa: E402
    CandidateSolution,
    DroScope,
    Objective,
    OptimizationProblem,
    Parameter,
    StatisticalOptions,
    SolutionClaims,
    Termination,
    Variable,
    candidate_from_result,
    verify_solution,
)
from orbitopt.optimization.dro import solve_dro  # noqa: E402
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

QUICK = StatisticalOptions(n_samples=512, seed=20261202)
EMP5 = Distribution("empirical", samples=(1.0, 2.0, 3.0, 4.0, 5.0))
EMP3 = Distribution("empirical", samples=(1.0, 2.0, 3.0))
LAW = "(x - d)**2"


def demand_problem() -> OptimizationProblem:
    return OptimizationProblem(
        id="dro-boundary", title="Quadratic loss under uncertain demand",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="1"),),
        parameters=(Parameter("d", 1.0, "1", "demand"),),
        objectives=(Objective("cost", LAW, unit="1"),))


def wrapper(law: Distribution, moment: AmbiguitySet, support: UncertaintySet | None = None) -> UncertainProblem:
    up = UncertainProblem(demand_problem(), UncertaintyModel(
        parameters=(UncertainParameter("d", law),),
        sets=(support,) if support is not None else (),
        ambiguity_sets=(moment,),
        objective_operators=(Operator("cost", "dro_expectation", ambiguity="ball"),)))
    assert validate_uncertain_problem(up) == []
    return up


def moment_set(mean: float, radius: float, support: str | None = None) -> AmbiguitySet:
    return AmbiguitySet("ball", "moment", ("d",), mean=(mean,), mean_radius=radius, support=support)


def interval(lo: float, hi: float) -> UncertaintySet:
    return UncertaintySet("sup", "interval", ("d",), lower=(lo,), upper=(hi,))


def certificate(sol) -> dict:
    return next(e.data for e in sol.evidence if e.kind == "optimality_certificate")


def forged(scope: str, **validity: bool) -> dict:
    entry = {"scope": scope, "support_bounded": False, "support_carried": False, "convex_on_grid": False}
    entry.update(validity)
    return {"optimality_certificate": {"scope": scope, "continuous_support_certified":
                                        scope == "moment_bound_exact", "items": {"cost": entry}}}


def test_the_package_exports_the_boundary_vocabulary():
    assert [scope.value for scope in DroScope] == [
        "continuous_support_unverified", "continuous_support_approximate", "empirical_ambiguity_exact",
        "moment_bound_exact"]
    assert not DroScope.EMPIRICAL_AMBIGUITY_EXACT.exact_on_support
    assert not DroScope.CONTINUOUS_SUPPORT_APPROXIMATE.exact_on_support
    assert DroScope.MOMENT_BOUND_EXACT.exact_on_support and DroScope.MOMENT_BOUND_EXACT.exact_on_model


def test_a_moment_set_over_atoms_is_exact_on_the_atoms_and_says_so():
    sol = solve_dro(wrapper(EMP5, moment_set(3.0, 0.5)), seed=1)
    assert sol.termination is Termination.CONVERGED
    assert sol.scope is DroScope.EMPIRICAL_AMBIGUITY_EXACT
    assert sol.model_certified and not sol.continuous_support_certified
    validity = certificate(sol)["items"]["cost"]
    assert validity["support"] == "discrete" and validity["support_carried"] and validity["grid_cover"] == 0.0
    refusal = solve_dro(wrapper(EMP5, moment_set(3.0, 0.5)), seed=1, require_continuous_support=True)
    assert refusal.termination is Termination.ERROR
    assert "require_continuous_support refused" in refusal.message
    assert "empirical ambiguity exact" in refusal.message


def test_a_declared_support_the_grid_carries_is_certified_over_the_continuum():
    sol = solve_dro(wrapper(EMP3, moment_set(2.0, 0.5, "sup"), interval(1.0, 3.0)), seed=1, convex=("cost",))
    assert sol.termination is Termination.CONVERGED
    assert sol.scope is DroScope.MOMENT_BOUND_EXACT
    assert sol.model_certified and sol.continuous_support_certified
    assert certificate(sol)["items"]["cost"]["convex_declared"] is True
    x = sol.x["x"]
    # The worst mean-2.5 law on [1, 3] puts mass (3 - 2.5) / (3 - 1) on d = 1: the chord, by hand.
    chord = 0.25 * (x - 1.0) ** 2 + 0.75 * (x - 3.0) ** 2
    assert sol.worst_case_objective == pytest.approx(chord, abs=1e-4)
    assert solve_dro(wrapper(EMP3, moment_set(2.0, 0.5, "sup"), interval(1.0, 3.0)), seed=1, convex=("cost",),
                    require_continuous_support=True).termination is Termination.CONVERGED


def law_wrapper(law_text: str, law: Distribution, ambiguity: AmbiguitySet,
                support: UncertaintySet | None = None) -> UncertainProblem:
    problem = OptimizationProblem(
        id="dro-boundary-law", title="An attacked function of the reviewer's choosing",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="1"),),
        parameters=(Parameter("d", 1.0, "1", "demand"),), objectives=(Objective("cost", law_text, unit="1"),))
    up = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", law),), sets=(support,) if support is not None else (),
        ambiguity_sets=(ambiguity,), objective_operators=(Operator("cost", "dro_expectation", ambiguity="ball"),)))
    assert validate_uncertain_problem(up) == []
    return up


def test_convexity_on_the_atoms_alone_never_certifies_the_continuum():
    # Concave in d: both atoms score (x - 2)^2 - 1, but the point mass at d = 2 (a member of the
    # mean box on [1, 3]) scores (x - 2)^2. Two atoms always look convex; the chord is not the supremum.
    up = law_wrapper("(x - 2)**2 - (d - 2)**2", Distribution("empirical", samples=(1.0, 3.0)),
                     moment_set(2.0, 0.5, "sup"), interval(1.0, 3.0))
    sol = solve_dro(up, seed=1)
    assert sol.termination is Termination.CONVERGED
    assert certificate(sol)["items"]["cost"]["convex_on_grid"] is True
    assert sol.scope is not DroScope.MOMENT_BOUND_EXACT and not sol.continuous_support_certified
    refusal = solve_dro(up, seed=1, require_continuous_support=True)
    assert refusal.termination is Termination.ERROR


def test_unsorted_empirical_samples_seal_the_same_boundary_as_sorted_ones():
    sup = interval(0.0, 6.0)
    readings = []
    for samples in ((1.0, 2.0, 3.0, 4.0, 5.0), (1.0, 5.0, 2.0, 4.0, 3.0)):
        law = Distribution("empirical", samples=samples)
        ball = AmbiguitySet("ball", "wasserstein", ("d",), reference=(law,), radius=0.5, support="sup")
        sol = solve_dro(law_wrapper("3 * d + 0 * x", law, ball, sup), seed=1, lipschitz={"cost": 3.0})
        items = certificate(sol)["items"]["cost"]
        readings.append((sol.scope, items["lipschitz_measured"], items["lipschitz_verified"]))
    assert readings[0] == readings[1]
    assert readings[0][1] == pytest.approx(3.0) and readings[0][2] is True


def test_a_thinned_empirical_reference_is_not_its_own_support():
    law = Distribution("empirical", samples=tuple(float(v) for v in range(1, 10)))
    ball = AmbiguitySet("ball", "wasserstein", ("d",), reference=(law,), radius=0.01)
    sol = solve_dro(law_wrapper("(x - d)**2", law, ball), seed=1, options={"max_atoms": 4})
    assert sol.termination is Termination.CONVERGED
    assert sol.scope is not DroScope.EMPIRICAL_AMBIGUITY_EXACT and not sol.model_certified
    assert certificate(sol)["items"]["cost"]["support"] == "continuous"


def test_the_verifier_moves_only_the_mass_a_total_variation_ball_allows():
    # atoms 0, 1, 2 with mass 0.1, 0.45, 0.45 and radius 0.3: the lowest atom holds only 0.1, so the
    # best member law reaches 1.35 + 0.1 * 2 + 0.2 * 1 = 1.75, not 1.35 + 0.3 * 2 = 1.95
    law = Distribution("empirical", samples=(0.0, 1.0, 2.0), weights=(0.1, 0.45, 0.45))
    ball = AmbiguitySet("ball", "total-variation", ("d",), reference=(law,), radius=0.3)
    up = law_wrapper("d + 0 * x", law, ball)
    report = verify_solution(up, CandidateSolution(x={"x": 0.0}, solver_id="t",
                                                   claims=SolutionClaims(dro={"objective/cost": 1.75})),
                             options=QUICK)
    check = next(c for c in report.checks if c["id"] == "dro:objective/cost")
    assert check["status"] == "ok" and check["lower_bound"] == pytest.approx(1.75)


def test_the_verifier_keeps_wasserstein_transports_inside_the_declared_support():
    # outside [1, 5] the attacked function jumps; a translated reference that leaves the support is
    # not a member of the set, so it cannot refute the honest supremum 3.5 of E[d] over the ball
    law = Distribution("empirical", samples=(1.0, 2.0, 3.0, 4.0, 5.0))
    ball = AmbiguitySet("ball", "wasserstein", ("d",), reference=(law,), radius=0.5, support="sup")
    up = law_wrapper("d + 50 * (abs(d - 3) - 2 + abs(abs(d - 3) - 2)) + 0 * x", law, ball, interval(1.0, 5.0))
    report = verify_solution(up, CandidateSolution(x={"x": 0.0}, solver_id="t",
                                                   claims=SolutionClaims(dro={"objective/cost": 3.5})),
                             options=QUICK)
    check = next(c for c in report.checks if c["id"] == "dro:objective/cost")
    assert check["status"] == "ok", check


def test_a_support_wider_than_the_atoms_is_a_stated_bound_not_an_exact_claim():
    up = wrapper(EMP5, moment_set(3.0, 1.0, "sup"), interval(0.0, 6.0))
    sol = solve_dro(up, seed=1, lipschitz={"cost": 12.0})
    assert sol.termination is Termination.CONVERGED
    assert sol.scope is DroScope.CONTINUOUS_SUPPORT_APPROXIMATE
    # The grid value is exact only for the grid: with support beyond it uncarried, the model's own
    # supremum is the continuum's, which this tag bounds rather than attains.
    assert not sol.model_certified and not sol.continuous_support_certified
    validity = certificate(sol)["items"]["cost"]
    assert validity["support"] == "continuous" and not validity["support_carried"]
    assert validity["grid_cover"] == pytest.approx(1.0)  # the support ends sit one unit past the outer atoms
    value, bound = sol.worst_case_objective, validity["continuum_bound"]
    assert bound == pytest.approx(value + 2.0 * 12.0 * validity["grid_cover"], rel=1e-6)
    assert bound > value and validity["continuum_slack"] == pytest.approx(bound - value, abs=1e-9)
    # The true continuum value is 9.0 (two-point on d = 0 and 6 at mean 4): the stated bound covers it.
    assert bound > 9.0
    assert solve_dro(up, seed=1, lipschitz={"cost": 12.0},
                    require_continuous_support=True).termination is Termination.ERROR


def test_a_refuted_lipschitz_constant_and_an_unbounded_support_both_fail_closed():
    up = wrapper(EMP5, moment_set(3.0, 1.0, "sup"), interval(0.0, 6.0))
    refuted = solve_dro(up, seed=1, lipschitz={"cost": 0.1})
    assert refuted.scope is DroScope.CONTINUOUS_SUPPORT_UNVERIFIED
    assert not refuted.continuous_support_certified
    assert certificate(refuted)["items"]["cost"]["lipschitz_verified"] is False
    assert certificate(refuted)["items"]["cost"]["lipschitz_measured"] > 0.1
    silent = solve_dro(up, seed=1)
    assert silent.scope is DroScope.CONTINUOUS_SUPPORT_UNVERIFIED
    open_set = solve_dro(wrapper(EMP5, moment_set(3.0, 1.0)), seed=1, lipschitz={"cost": 12.0})
    assert open_set.scope is DroScope.EMPIRICAL_AMBIGUITY_EXACT
    unbounded = solve_dro(wrapper(Distribution("normal", mean=3.0, sd=2.0), moment_set(3.0, 1.0)),
                          seed=2, lipschitz={"cost": 12.0})
    assert unbounded.scope is DroScope.CONTINUOUS_SUPPORT_UNVERIFIED
    assert certificate(unbounded)["items"]["cost"]["support_bounded"] is False
    assert certificate(unbounded)["items"]["cost"]["grid_cover"] is None


def test_a_continuous_law_is_never_reported_as_an_empirical_boundary():
    for law in (Distribution("uniform", lower=1.0, upper=5.0), Distribution("normal", mean=3.0, sd=1.0)):
        declared = solve_dro(wrapper(law, moment_set(3.0, 1.0, "sup"), interval(1.0, 5.0)), seed=2,
                            lipschitz={"cost": 12.0})
        assert declared.scope is not DroScope.EMPIRICAL_AMBIGUITY_EXACT
        assert not declared.continuous_support_certified
        assert certificate(declared)["items"]["cost"]["support"] == "continuous"
        assert declared.scope in (DroScope.CONTINUOUS_SUPPORT_APPROXIMATE, DroScope.CONTINUOUS_SUPPORT_UNVERIFIED)


def test_the_verifier_refutes_an_exact_continuum_claim_the_model_cannot_support():
    up = wrapper(Distribution("normal", mean=3.0, sd=1.0), moment_set(3.0, 1.0))
    report = verify_solution(up, CandidateSolution(
        x={"x": 3.0}, solver_id="orbitopt.dro", termination="converged",
        claims=SolutionClaims(dro={"objective/cost": 9.0},
                              analytical=forged("moment_bound_exact", support_bounded=True, support_carried=True,
                                                convex_on_grid=True))), options=QUICK)
    assert report.status == "falsified"
    check = next(c for c in report.checks if c["id"] == "dro_scope:objective/cost")
    assert check["status"] == "falsified"
    assert "no interval support" in check["detail"]
    assert any(f["code"] == "dro_scope_overclaim" for f in report.findings)


def test_the_verifier_refutes_an_empirical_scope_over_a_continuous_law():
    up = wrapper(Distribution("normal", mean=3.0, sd=1.0), moment_set(3.0, 1.0))
    report = verify_solution(up, CandidateSolution(
        x={"x": 3.0}, solver_id="orbitopt.dro", termination="converged",
        claims=SolutionClaims(dro={"objective/cost": 9.0}, analytical=forged("empirical_ambiguity_exact"))),
        options=QUICK)
    assert report.status == "falsified"
    check = next(c for c in report.checks if c["id"] == "dro_scope:objective/cost")
    assert check["status"] == "falsified" and "normal" in check["detail"]
    assert any(f["code"] == "dro_scope_overclaim" for f in report.findings)


def test_the_verifier_refutes_a_self_contradictory_boundary():
    up = wrapper(EMP3, moment_set(2.0, 0.5, "sup"), interval(1.0, 3.0))
    report = verify_solution(up, CandidateSolution(
        x={"x": 2.0}, solver_id="orbitopt.dro", termination="converged",
        claims=SolutionClaims(dro={"objective/cost": 20.0}, analytical=forged(
            "moment_bound_exact", support_bounded=True, support_carried=False, convex_on_grid=True,
            convex_declared=True))), options=QUICK)
    check = next(c for c in report.checks if c["id"] == "dro_scope:objective/cost")
    assert check["status"] == "falsified" and "does not carry" in check["detail"]
    assert any(f["code"] == "dro_scope_overclaim" for f in report.findings)


def test_an_honest_boundary_and_a_missing_one_are_not_refuted():
    honest = verify_solution(wrapper(EMP5, moment_set(3.0, 0.5)), candidate_from_result(
        solve_dro(wrapper(EMP5, moment_set(3.0, 0.5)), seed=1), wrapper(EMP5, moment_set(3.0, 0.5))), options=QUICK)
    check = next(c for c in honest.checks if c["id"] == "dro_scope:objective/cost")
    assert check["status"] == "ok"
    # The E16C-02 fail-closed contract caps the verdict below qualified: the verifier scores
    # the empirical statistics of 'dro_expectation' but does not independently bound that
    # contract, so the honest boundary is not refuted yet no pass can stand on it.
    assert honest.status == "inconclusive"
    doc = honest.to_dict()
    assert doc["certificate_tier"] == "UNVERIFIED"
    assert any(g["code"] == "operator_not_gradeable" for g in doc["contract"]["gaps"])
    silent = verify_solution(wrapper(EMP5, moment_set(3.0, 0.5)), CandidateSolution(
        x={"x": 3.0}, solver_id="someone.else", termination="converged",
        claims=SolutionClaims(dro={"objective/cost": 4.0})), options=QUICK)
    check = next(c for c in silent.checks if c["id"] == "dro_scope:objective/cost")
    assert check["status"] == "not_run"
    assert not any(f["code"] == "dro_scope_overclaim" for f in silent.findings)


def test_a_grid_value_is_refuted_by_the_support_end_law_the_grid_never_scored():
    """The boundary gap, measured: the same design, claimed under a support the run did not carry."""
    solved = solve_dro(wrapper(EMP5, moment_set(3.0, 1.0)), seed=1)
    assert solved.scope is DroScope.EMPIRICAL_AMBIGUITY_EXACT
    assert solved.worst_case_objective == pytest.approx(4.0, abs=1e-4)
    # The same mean box confined to [0, 6] admits the two-point law at the ends: its
    # mean-4 expectation at x = 3 is 9.0, which no law on the reference atoms reaches.
    report = verify_solution(wrapper(EMP5, moment_set(3.0, 1.0, "sup"), interval(0.0, 6.0)),
                             candidate_from_result(solved, wrapper(EMP5, moment_set(3.0, 1.0, "sup"),
                                                                   interval(0.0, 6.0))), options=QUICK)
    assert report.status == "falsified"
    check = next(c for c in report.checks if c["id"] == "dro:objective/cost")
    assert check["status"] == "falsified"
    assert check["lower_bound"] == pytest.approx(9.0, abs=1e-6)
    trace = next(t for t in report.traces if t.source == "adversarial")
    assert trace.xi["d"] in (0.0, 6.0)


def test_the_verifier_refutes_an_exact_chord_resting_on_grid_convexity_alone():
    up = wrapper(EMP3, moment_set(2.0, 0.5, "sup"), interval(1.0, 3.0))
    report = verify_solution(up, CandidateSolution(
        x={"x": 2.0}, solver_id="orbitopt.dro", termination="converged",
        claims=SolutionClaims(dro={"objective/cost": 20.0}, analytical=forged(
            "moment_bound_exact", support_bounded=True, support_carried=True, convex_on_grid=True))), options=QUICK)
    check = next(c for c in report.checks if c["id"] == "dro_scope:objective/cost")
    assert check["status"] == "falsified" and "convex_declared" in check["detail"]
