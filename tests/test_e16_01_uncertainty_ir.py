"""E16-01: the uncertainty-aware optimization IR (ADR optimization-0002).

The five uncertainty-aware problem classes parse, validate, round-trip and digest;
a deterministic Optimization IR document reads unchanged through the same
boundary; malformed specs are rejected with a specific code and path; unit and
dimension rules bite; and capability metadata routes a problem to a backend that
can take it.
"""

import dataclasses
import json
from math import inf

import pytest

from orbitopt.optimization import (
    Constraint,
    ErrorCode,
    Expression,
    InvalidProblemError,
    Objective,
    OptimizationProblem,
    Parameter,
    Variable,
    parse_problem,
    validate_problem,
)
from orbitopt.optimization.uncertainty import (
    AMBIGUITY_KINDS,
    BOUNDED_MARGINAL_KINDS,
    CONSTRAINT_OPERATORS,
    MARGINAL_KINDS,
    NORMS,
    OBJECTIVE_OPERATORS,
    OPERATORS,
    SAMPLING_OPERATORS,
    SET_KINDS,
    UNCERTAINTY_SCHEMA,
    UNCERTAINTY_SCHEMA_VERSION,
    AmbiguitySet,
    Distribution,
    Operator,
    UncertainParameter,
    UncertainProblem,
    UncertaintyModel,
    UncertaintyCapability,
    UncertaintyClass,
    UncertaintyModel,
    UncertaintySet,
    UncertaintyStructure,
    classify_uncertainty,
    load_schema,
    compatible_capabilities,
    parse_uncertain_problem,
    validate_uncertain_problem,
)

replace = dataclasses.replace

RHO = Parameter("rho", 1.225, "kg/m^3", "density")
CD = Parameter("cd", 0.35, "", "drag coefficient")


def entry(**overrides) -> OptimizationProblem:
    """An entry-door trajectory problem whose objective and constraint read ``rho`` and ``cd``."""
    fields = dict(
        id="entry-door",
        title="Entry door",
        variables=(Variable("alpha", lower=0.0, upper=90.0, unit="deg"), Variable("v", lower=0.0, unit="m/s")),
        parameters=(RHO, CD, Parameter("t", 100.0, "s", "burn time"), Parameter("k", 2.0, "", "shape")),
        objectives=(Objective("q", "cd * rho * v**2", unit="Pa"), Objective("mass", "t * k", unit="s")),
        constraints=(Constraint("heat", "cd * rho * v**2", "<=", 5000.0, unit="Pa"),),
    )
    return OptimizationProblem(**{**fields, **overrides})


def with_problem(problem: UncertainProblem, **fields) -> UncertainProblem:
    """``problem`` with its embedded deterministic problem replaced."""
    return replace(problem, problem=replace(problem.problem, **fields))


def with_model(problem, **fields) -> UncertainProblem:
    """``problem`` (wrapped or not) with an uncertainty section built from ``fields``."""
    return UncertainProblem(getattr(problem, "problem", problem), UncertaintyModel(**fields))


def codes(problem: UncertainProblem) -> dict[ErrorCode, str]:
    """Every reported code, mapped to the first path that carries it."""
    found: dict[ErrorCode, str] = {}
    for error in validate_uncertain_problem(problem):
        found.setdefault(error.code, error.path)
    return found


UNIFORM_RHO = Distribution("uniform", lower=1.0, upper=1.4)
SAMPLES = Distribution("empirical", samples=(1.0, 1.2, 1.4))
UNIFORM_CD = Distribution("uniform", lower=0.3, upper=0.4)
GUST = UncertaintySet("gust", "interval", ("rho", "cd"), lower=(1.0, 0.30), upper=(1.4, 0.40))
MOMENT = AmbiguitySet("moment", "moment", ("rho",), mean=(1.2,), mean_radius=0.1)
WASSERSTEIN = AmbiguitySet("ball", "wasserstein", ("rho",), reference=(SAMPLES,), radius=0.2)


# --- one wrapper per target problem class -------------------------------------

def expectation() -> UncertainProblem:
    """min E_rho[q] s.t. Pr-style risk left out: the plain stochastic objective."""
    return with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                      objective_operators=(Operator("q", "expectation"),),
                      constraint_operators=(Operator("heat", "expectation"),))


def worst_case() -> UncertainProblem:
    """min max_{(rho, cd) in gust} q: a box, and the same shape as an ellipsoid and a budget set."""
    return with_model(entry(), parameters=(UncertainParameter("rho"), UncertainParameter("cd")), sets=(GUST,),
                      objective_operators=(Operator("q", "worst_case", set="gust"),),
                      constraint_operators=(Operator("heat", "worst_case", set="gust"),))


def cvar() -> UncertainProblem:
    """min CVaR_0.95[q] and the 90% CVaR of the heating constraint."""
    return with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                      objective_operators=(Operator("q", "cvar", alpha=0.95),),
                      constraint_operators=(Operator("heat", "cvar", alpha=0.9),))


def mean_variance() -> UncertainProblem:
    """min E[q] + 0.5 Var[q]."""
    return with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                      objective_operators=(Operator("q", "mean_variance", risk_aversion=0.5),),
                      constraint_operators=(Operator("heat", "expectation"),))


def chance() -> UncertainProblem:
    """Pr(heat <= 5000 Pa) >= 0.95 alongside the mean objective."""
    return with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                      objective_operators=(Operator("q", "expectation"),),
                      constraint_operators=(Operator("heat", "chance", epsilon=0.05),))


def dro() -> UncertainProblem:
    """min sup_{P in moment set} E_P[q]: the ambiguity set is what makes it DRO."""
    return with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),), ambiguity_sets=(MOMENT,),
                      objective_operators=(Operator("q", "dro_expectation", ambiguity="moment"),),
                      constraint_operators=(Operator("heat", "dro_expectation", ambiguity="moment"),))


CASES = {"expectation": (expectation, UncertaintyClass.EXPECTATION),
         "worst-case": (worst_case, UncertaintyClass.WORST_CASE),
         "cvar": (cvar, UncertaintyClass.CVAR),
         "mean-variance": (mean_variance, {UncertaintyClass.EXPECTATION, UncertaintyClass.MEAN_VARIANCE}),
         "chance": (chance, {UncertaintyClass.CHANCE, UncertaintyClass.EXPECTATION}),
         "dro-expectation": (dro, UncertaintyClass.DISTRIBUTIONALLY_ROBUST)}


@pytest.mark.parametrize("name", list(CASES))
def test_a_target_class_validates_round_trips_and_classifies(name):
    build, expected = CASES[name]
    problem = build()
    assert validate_uncertain_problem(problem) == []
    document = json.loads(json.dumps(problem.to_dict()))
    assert document["schemaVersion"] == UNCERTAINTY_SCHEMA_VERSION
    again = parse_uncertain_problem(document)
    assert again.digest() == problem.digest()
    assert again.uncertainty == problem.uncertainty
    assert again.problem_digest() == problem.problem_digest()
    found = classify_uncertainty(again).classes
    assert set(found) == (set(expected) if isinstance(expected, (set, frozenset)) else {expected})
    assert found == tuple(c for c in UncertaintyClass if c in found)


def test_the_embedded_problem_is_untouched_by_the_uncertainty_section():
    plain = entry()
    assert UncertainProblem(plain).problem_digest() == plain.digest()
    assert worst_case().problem_digest() == plain.digest()
    assert worst_case().deterministic() == plain
    # the wrapper digest does move, because the uncertainty section is part of the contract
    assert worst_case().digest() != cvar().digest()
    assert parse_uncertain_problem(plain.to_dict()).problem_digest() == plain.digest()


def test_a_deterministic_document_reads_as_a_problem_with_no_uncertainty():
    problem = parse_uncertain_problem(entry().to_dict())
    assert isinstance(problem, UncertainProblem)
    assert problem.id == "entry-door"
    assert problem.xi_names == ()
    assert problem.uncertainty == UncertaintyModel()
    assert problem.operator_for("objective", "q") is None
    assert classify_uncertainty(problem).classes == (UncertaintyClass.DETERMINISTIC,)
    assert validate_uncertain_problem(problem) == []


def test_an_invalid_embedded_document_points_into_the_wrapper():
    with pytest.raises(InvalidProblemError) as raised:
        parse_uncertain_problem({"schemaVersion": UNCERTAINTY_SCHEMA_VERSION,
                                 "problem": {"schemaVersion": "1.1", "id": "entry-door"}})
    assert all(e.path.startswith("/problem") for e in raised.value.errors)
    assert "variables" in str(raised.value)


def test_the_older_schema_version_still_wraps():
    document = entry(id="old").to_dict()
    document["schemaVersion"] = "1.0"
    problem = parse_uncertain_problem(document)
    assert problem.id == "old"
    assert problem.problem.to_dict()["schemaVersion"] == "1.1"  # built at the current version


def test_the_two_digests_answer_different_questions():
    plain = entry()
    loose = with_model(plain, parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                       objective_operators=(Operator("q", "expectation"),),
                       constraint_operators=(Operator("heat", "expectation"),))
    tight = replace(loose, uncertainty=replace(loose.uncertainty,
                                              parameters=(UncertainParameter("rho", Distribution("uniform",
                                                                                                 lower=1.1,
                                                                                                 upper=1.3)),),))
    assert loose.digest() != tight.digest()
    assert loose.problem_digest() == tight.problem_digest() == plain.digest()


def test_titles_descriptions_and_metadata_are_outside_the_digest():
    left = expectation()
    right = replace(left, problem=replace(left.problem, title="another title", metadata={"run": 7},
                                         objectives=tuple(replace(o, description="reworded")
                                                          for o in left.problem.objectives),
                                         parameters=tuple(replace(p, description="reworded")
                                                          for p in left.problem.parameters)))
    assert left.digest() == right.digest()
    assert left.problem_digest() == right.problem_digest()
    assert left.digest() != replace(left, problem=replace(left.problem,
                                                          constraints=(Constraint(
                                                              "heat", "cd * rho * v**2", "<=", 4000.0,
                                                              unit="Pa"),),)).digest()


# --- units and scales ---------------------------------------------------------

def test_distribution_quantities_convert_to_si_by_the_parameter_unit():
    assert Distribution("uniform", lower=1.0, upper=1.4).to_si("kg/m^3")["lower"] == 1.0
    assert Distribution("normal", mean=2.0, sd=0.5).to_si("km") == {"kind": "normal", "mean": 2000.0, "sd": 500.0}
    assert Distribution("exponential", rate=2.0).to_si("min") == {"kind": "exponential", "rate": 2.0 / 60.0}
    assert Distribution("lognormal", median=3.0, sigma_log=0.1).to_si("km")["median"] == 3000.0
    scaled = Distribution("empirical", samples=(1.0, 3.0), weights=(1.0, 2.0)).to_si("h")
    assert scaled["samples"] == [3600.0, 10800.0] and scaled["weights"] == [1.0, 2.0]


def test_support_si_reports_the_support_a_sampler_cannot_leave():
    assert Distribution("uniform", lower=1.0, upper=1.4).support_si("g") == (0.001, 0.0014)
    assert Distribution("empirical", samples=(1.0, 3.0)).support_si("") == (1.0, 3.0)
    assert Distribution("normal", mean=0.0, sd=1.0).support_si("") == (-inf, inf)
    assert Distribution("lognormal", median=1.0, sigma_log=1.0).support_si("") == (0.0, inf)
    assert Distribution("uniform", lower=1.0, upper=1.4).bounded
    assert not Distribution("normal", mean=0.0, sd=1.0).bounded
    assert BOUNDED_MARGINAL_KINDS == frozenset({"uniform", "truncated-normal", "empirical"})


def test_an_uncertain_axis_must_name_a_parameter_of_the_embedded_problem():
    problem = with_model(entry(), parameters=(UncertainParameter("density", UNIFORM_RHO),))
    assert codes(problem)[ErrorCode.UNKNOWN_NAME] == "/uncertainty/parameters/0/name"
    assert codes(problem)[ErrorCode.UNKNOWN_NAME].endswith("/name")


def test_a_lognormal_on_a_dimensional_parameter_is_a_unit_mismatch():
    problem = with_model(entry(), parameters=(UncertainParameter("rho", Distribution("lognormal", median=1.2,
                                                                                     sigma_log=0.1)),))
    found = [e for e in validate_uncertain_problem(problem) if e.code is ErrorCode.UNIT_MISMATCH]
    assert [e.path for e in found] == ["/uncertainty/parameters/0/distribution/kind"]


def test_an_axis_unit_must_parse():
    problem = with_model(with_problem(UncertainProblem(entry()),
                                      parameters=entry().parameters + (Parameter("w", 1.0, "banana"),),
                                      objectives=entry().objectives + (Objective("w", "w", unit=""),)),
                         parameters=(UncertainParameter("w"),),
                         sets=(UncertaintySet("s", "ellipsoid", ("w",), weights=(1.0,), radius=1.0),),
                         objective_operators=(Operator("w", "worst_case", set="s"),))
    assert codes(problem)[ErrorCode.UNKNOWN_UNIT] == "/uncertainty/sets/0/names/0"


# --- every set and law shape that is offered is accepted ----------------------

@pytest.mark.parametrize("shape", [
    UncertaintySet("gust", "interval", ("rho", "cd"), lower=(1.0, 0.3), upper=(1.4, 0.4)),
    UncertaintySet("gust", "interval", ("rho", "cd"), center=(1.2, 0.35), lower=(1.0, 0.30), upper=(1.4, 0.40)),
    UncertaintySet("gust", "ellipsoid", ("rho", "cd"), weights=(0.1, 0.02), radius=2.0),
    UncertaintySet("gust", "ellipsoid", ("rho", "cd"), center=(1.2, 0.35), weights=(0.1, 0.02), radius=2.0),
    UncertaintySet("gust", "norm-budget", ("rho", "cd"), weights=(0.1, 0.02), radius=2.0, norm="l1", gamma=1),
    UncertaintySet("gust", "norm-budget", ("rho", "cd"), weights=(0.1, 0.02), radius=2.0, norm="linf"),
])
def test_every_set_shape_validates(shape):
    problem = replace(worst_case(), uncertainty=replace(worst_case().uncertainty, sets=(shape,)))
    assert validate_uncertain_problem(problem) == []


@pytest.mark.parametrize("law", [
    Distribution("uniform", lower=1.0, upper=1.4),
    Distribution("normal", mean=1.2, sd=0.1),
    Distribution("truncated-normal", lower=1.0, upper=1.4, mean=1.2, sd=0.1),
    Distribution("empirical", samples=(1.0, 1.2, 1.4)),
    Distribution("empirical", samples=(1.0, 1.2, 1.4), weights=(1.0, 0.5, 0.5)),
])
def test_every_law_shape_validates(law):
    problem = replace(expectation(), uncertainty=replace(expectation().uncertainty,
                                                        parameters=(UncertainParameter("rho", law),)))
    assert validate_uncertain_problem(problem) == []


def test_a_wasserstein_and_a_total_variation_ball_validate():
    wass = with_model(entry(), parameters=(UncertainParameter("rho", SAMPLES),),
                      ambiguity_sets=(AmbiguitySet("ball", "wasserstein", ("rho",), reference=(SAMPLES,),
                                                   radius=0.2, support="gust"),),
                      sets=(GUST,), objective_operators=(Operator("q", "worst_case", set="gust"),),
                      constraint_operators=(Operator("heat", "worst_case", set="gust"),))
    assert codes(wass)[ErrorCode.UNCOVERED_UNCERTAINTY] == "/uncertainty/ambiguity_sets/0"
    tv = with_model(entry(), parameters=(UncertainParameter("rho", SAMPLES),),
                    ambiguity_sets=(AmbiguitySet("tv", "total-variation", ("rho",), reference=(SAMPLES,),
                                                radius=0.1),),
                    objective_operators=(Operator("q", "dro_expectation", ambiguity="tv"),),
                    constraint_operators=(Operator("heat", "dro_expectation", ambiguity="tv"),))
    assert validate_uncertain_problem(tv) == []
    second = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),
                                             UncertainParameter("cd", UNIFORM_CD)),
                        ambiguity_sets=(AmbiguitySet("mom", "moment", ("rho", "cd"), mean=(1.2, 0.35),
                                                     sd=(0.1, 0.02), moments="second", mean_radius=0.1,
                                                     cov_radius=0.25),),
                        objective_operators=(Operator("q", "dro_expectation", ambiguity="mom"),),
                        constraint_operators=(Operator("heat", "dro_expectation", ambiguity="mom"),))
    assert validate_uncertain_problem(second) == []


def test_worst_case_and_a_chance_constraint_coexist_in_one_problem():
    both = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO), UncertainParameter("cd")),
                      sets=(GUST,),
                      objective_operators=(Operator("q", "worst_case", set="gust"),),
                      constraint_operators=(Operator("heat", "chance", epsilon=0.01),))
    found = codes(both)
    assert ErrorCode.MISSING_UNCERTAINTY_MODEL in found  # a chance constraint needs cd's law too
    single = replace(both, uncertainty=replace(both.uncertainty,
                                              parameters=(UncertainParameter("rho", UNIFORM_RHO),
                                                          UncertainParameter("cd", UNIFORM_CD))))
    assert validate_uncertain_problem(single) == []
    assert set(classify_uncertainty(single).classes) == {UncertaintyClass.WORST_CASE, UncertaintyClass.CHANCE}


# --- malformed specs ----------------------------------------------------------

def test_an_uncertain_parameter_must_be_modeled_by_something():
    problem = with_model(entry(), parameters=(UncertainParameter("rho"),))
    assert codes(problem) == {ErrorCode.MISSING_UNCERTAINTY_MODEL: "/uncertainty/parameters/0",
                              ErrorCode.UNCOVERED_UNCERTAINTY: "/problem/objectives/0"}


def test_names_are_unique_and_valid():
    assert codes(with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),
                                                 UncertainParameter("rho", UNIFORM_RHO)))) \
        == {ErrorCode.DUPLICATE_NAME: "/uncertainty/parameters/1/name",
            ErrorCode.UNCOVERED_UNCERTAINTY: "/problem/objectives/0"}
    assert codes(with_model(entry(), parameters=(UncertainParameter("_rho", UNIFORM_RHO),))) \
        == {ErrorCode.INVALID_NAME: "/uncertainty/parameters/0/name"}
    assert codes(replace(worst_case(), uncertainty=replace(worst_case().uncertainty,
                                                          sets=(GUST, GUST))))[ErrorCode.DUPLICATE_NAME] \
        == "/uncertainty/sets/1/name"


def test_nothing_may_read_xi_and_be_scored_as_though_it_did_not():
    assert codes(with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),))) \
        == {ErrorCode.UNCOVERED_UNCERTAINTY: "/problem/objectives/0"}
    identity = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                          objective_operators=(Operator("q", "identity"),),
                          constraint_operators=(Operator("heat", "identity"),))
    assert codes(identity)[ErrorCode.UNCOVERED_UNCERTAINTY] == "/problem/objectives/0"


def test_an_operator_must_score_a_real_dependency():
    problem = with_model(entry(), objective_operators=(Operator("mass", "expectation"),))
    assert codes(problem)[ErrorCode.UNCOVERED_UNCERTAINTY] == "/problem/objectives/1"


def test_a_sampling_operator_needs_every_uncertain_parameter_distributed():
    problem = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO), UncertainParameter("cd")),
                         sets=(GUST,), objective_operators=(Operator("q", "expectation"),),
                         constraint_operators=(Operator("heat", "expectation"),))
    assert codes(problem)[ErrorCode.MISSING_UNCERTAINTY_MODEL] == "/uncertainty/objective_operators/0"


def test_a_declared_set_or_ambiguity_set_must_be_used():
    spare = UncertaintySet("spare", "interval", ("rho", "cd"), lower=(1.0, 0.3), upper=(1.4, 0.4))
    unused_set = replace(worst_case(), uncertainty=replace(worst_case().uncertainty, sets=(GUST, spare)))
    assert codes(unused_set) == {ErrorCode.UNCOVERED_UNCERTAINTY: "/uncertainty/sets/1"}
    unused_ambiguity = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                                  ambiguity_sets=(MOMENT, WASSERSTEIN),
                                  objective_operators=(Operator("q", "dro_expectation", ambiguity="moment"),),
                                  constraint_operators=(Operator("heat", "dro_expectation", ambiguity="moment"),))
    assert codes(unused_ambiguity)[ErrorCode.UNCOVERED_UNCERTAINTY] == "/uncertainty/ambiguity_sets/1"


def test_an_operator_names_only_the_item_it_scores():
    problem = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                         objective_operators=(Operator("ghost", "expectation"),))
    assert codes(problem)[ErrorCode.UNKNOWN_NAME] == "/uncertainty/objective_operators/0/name"


def test_an_operator_takes_exactly_the_field_it_needs():
    missing = with_model(entry(), parameters=(UncertainParameter("rho"),),
                         objective_operators=(Operator("q", "worst_case"),))
    assert codes(missing)[ErrorCode.MODEL_FIELDS] == "/uncertainty/objective_operators/0/set"
    surplus = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                         objective_operators=(Operator("q", "cvar", alpha=0.9, set="gust"),),
                         constraint_operators=(Operator("heat", "cvar", alpha=0.9),))
    assert codes(surplus)[ErrorCode.MODEL_FIELDS] == "/uncertainty/objective_operators/0/set"


def test_an_operator_must_be_allowed_where_it_appears():
    chance_objective = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                                  objective_operators=(Operator("q", "chance", epsilon=0.05),))
    assert codes(chance_objective)[ErrorCode.INVALID_VALUE] == "/uncertainty/objective_operators/0/operator"
    variance_constraint = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                                     constraint_operators=(Operator("heat", "mean_variance", risk_aversion=1.0),))
    assert codes(variance_constraint)[ErrorCode.INVALID_VALUE] == "/uncertainty/constraint_operators/0/operator"


def test_a_chance_statement_needs_an_inequality():
    equal = with_problem(with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                                    constraint_operators=(Operator("eq", "chance", epsilon=0.05),)),
                         constraints=(Constraint("eq", "cd * rho * v**2", "==", 5000.0, unit="Pa"),))
    found = validate_uncertain_problem(equal)
    assert any(e.code is ErrorCode.INVALID_VALUE and "equality" in e.message for e in found)


@pytest.mark.parametrize("where,field,value", [
    ("objective_operators", "alpha", 1.5), ("objective_operators", "alpha", 0.0),
    ("constraint_operators", "epsilon", 1.0), ("constraint_operators", "epsilon", 0.0),
    ("objective_operators", "risk_aversion", -1.0),
])
def test_operator_parameters_are_ranges_not_suggestions(where, field, value):
    operator = {"alpha": "cvar", "epsilon": "chance", "risk_aversion": "mean_variance"}[field]
    problem = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                         objective_operators=(Operator("q", operator, **{field: value}),) if where == "objective_operators"
                         else (Operator("q", "expectation"),),
                         constraint_operators=(Operator("heat", operator, **{field: value}),)
                         if where == "constraint_operators" else (Operator("heat", "expectation"),))
    assert codes(problem)[ErrorCode.INVALID_VALUE] == f"/uncertainty/{where}/0/{field}"


def test_interval_and_law_bounds_are_ordered_and_finite():
    inverted_law = with_model(entry(), parameters=(UncertainParameter("rho", Distribution("uniform", lower=1.4,
                                                                                          upper=1.0)),))
    assert codes(inverted_law)[ErrorCode.BOUNDS_ORDER] == "/uncertainty/parameters/0/distribution/lower"
    inverted_box = replace(worst_case(), uncertainty=replace(worst_case().uncertainty,
                                                            sets=(UncertaintySet("gust", "interval", ("rho", "cd"),
                                                                                 lower=(1.4, 0.30),
                                                                                 upper=(1.0, 0.40)),),))
    assert codes(inverted_box)[ErrorCode.BOUNDS_ORDER] == "/uncertainty/sets/0/lower/0"
    assert codes(with_model(entry(), parameters=(UncertainParameter(
        "rho", Distribution("uniform", lower=float("nan"), upper=1.0)),)))[ErrorCode.NON_FINITE] \
        == "/uncertainty/parameters/0/distribution/lower"
    assert codes(with_model(entry(), parameters=(UncertainParameter(
        "rho", Distribution("normal", mean=1.2, sd=-0.1)),)))[ErrorCode.INVALID_VALUE] \
        == "/uncertainty/parameters/0/distribution/sd"


def test_each_kind_takes_only_its_own_fields():
    surplus = with_model(entry(), parameters=(UncertainParameter("rho", Distribution("uniform", lower=1.0,
                                                                                     upper=1.4, sd=0.1)),))
    assert codes(surplus)[ErrorCode.MODEL_FIELDS] == "/uncertainty/parameters/0/distribution/sd"
    weights = with_model(entry(), parameters=(UncertainParameter("rho", Distribution("empirical", samples=(1.0, 1.2),
                                                                                    weights=(1.0,))),))
    assert codes(weights)[ErrorCode.INVALID_VALUE] == "/uncertainty/parameters/0/distribution/weights"
    ellipsoid = with_model(entry(), parameters=(UncertainParameter("rho"), UncertainParameter("cd")),
                           sets=(UncertaintySet("gust", "ellipsoid", ("rho", "cd"), weights=(0.1,), radius=1.0),),
                           objective_operators=(Operator("q", "worst_case", set="gust"),))
    assert codes(ellipsoid)[ErrorCode.INVALID_VALUE] == "/uncertainty/sets/0/weights"
    gamma = replace(worst_case(), uncertainty=replace(worst_case().uncertainty,
                                                      sets=(UncertaintySet("gust", "norm-budget", ("rho", "cd"),
                                                                           weights=(0.1, 0.02), radius=1.0,
                                                                           norm="l1", gamma=9),),))
    assert codes(gamma)[ErrorCode.INVALID_VALUE] == "/uncertainty/sets/0/gamma"
    cov = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                     ambiguity_sets=(AmbiguitySet("m", "moment", ("rho",), mean=(1.2,), moments="first",
                                                  mean_radius=0.1, cov_radius=0.5),),
                     objective_operators=(Operator("q", "dro_expectation", ambiguity="m"),))
    assert codes(cov)[ErrorCode.MODEL_FIELDS] == "/uncertainty/ambiguity_sets/0/cov_radius"


def test_a_set_axis_must_be_uncertain_and_an_ambiguity_reference_empirical():
    axis = with_model(entry(), parameters=(UncertainParameter("rho"),),
                      sets=(UncertaintySet("gust", "interval", ("rho", "cd"), lower=(1.0, 0.3), upper=(1.4, 0.4)),),
                      objective_operators=(Operator("q", "worst_case", set="gust"),))
    assert codes(axis)[ErrorCode.UNKNOWN_NAME] == "/uncertainty/sets/0/names/1"
    reference = with_model(entry(), parameters=(UncertainParameter("rho", UNIFORM_RHO),),
                           ambiguity_sets=(AmbiguitySet("ball", "wasserstein", ("rho",),
                                                        reference=(Distribution("normal", mean=1.2, sd=0.1),),
                                                        radius=0.2),),
                           objective_operators=(Operator("q", "dro_expectation", ambiguity="ball"),))
    assert codes(reference)[ErrorCode.INVALID_VALUE] == "/uncertainty/ambiguity_sets/0/reference/0/kind"
    support = with_model(entry(), parameters=(UncertainParameter("rho", SAMPLES),),
                         ambiguity_sets=(AmbiguitySet("ball", "wasserstein", ("rho",), reference=(SAMPLES,),
                                                      radius=0.2, support="ghost"),),
                         objective_operators=(Operator("q", "dro_expectation", ambiguity="ball"),))
    assert codes(support)[ErrorCode.UNKNOWN_NAME] == "/uncertainty/ambiguity_sets/0/support"
    radius = with_model(entry(), parameters=(UncertainParameter("rho", SAMPLES),),
                        ambiguity_sets=(AmbiguitySet("tv", "total-variation", ("rho",), reference=(SAMPLES,),
                                                     radius=2.0),),
                        objective_operators=(Operator("q", "dro_expectation", ambiguity="tv"),))
    assert codes(radius)[ErrorCode.INVALID_VALUE] == "/uncertainty/ambiguity_sets/0/radius"


def test_a_tool_call_objective_must_also_be_scored_when_it_reads_xi():
    from orbitopt.optimization import ToolCall
    problem = with_model(with_problem(UncertainProblem(entry()),
                                      objectives=(Objective("q", ToolCall("aero.q", {"rho": "rho"}), unit="Pa"),
                                                  Objective("mass", "t * k", unit="s"),),
                                      constraints=()),
                         parameters=(UncertainParameter("rho", UNIFORM_RHO),))
    assert codes(problem) == {ErrorCode.UNCOVERED_UNCERTAINTY: "/problem/objectives/0"}


@pytest.mark.parametrize("document", [
    {"extra": 1},
    {"uncertainty": {"parameters": [{"name": "rho", "kind": "uniform"}]}},
    {"uncertainty": {"parameters": [{"name": "rho", "distribution": {"kind": "cauchy"}}]}},
    {"uncertainty": {"parameters": [{"name": "rho", "distribution": {}}]}},
    {"uncertainty": {"sets": [{"name": "s", "kind": "ball", "names": ["rho"]}]}},
    {"uncertainty": {"sets": [{"kind": "interval", "names": ["rho"]}]}},
    {"uncertainty": {"ambiguity_sets": [{"name": "a", "kind": "kolmogorov", "names": ["rho"]}]}},
    {"uncertainty": {"objective_operators": [{"name": "q", "operator": "mean_variance", "nonsense": 1}]}},
    {"uncertainty": {"objective_operators": [{"operator": "cvar"}]}},
    {"uncertainty": {"objective_operators": [{"name": "q", "operator": "cvar", "alpha": "0.9"}]}},
])
def test_the_schema_rejects_structure_before_values(document):
    with pytest.raises(InvalidProblemError) as raised:
        parse_uncertain_problem({"schemaVersion": UNCERTAINTY_SCHEMA_VERSION, "problem": entry().to_dict(),
                                 **document})
    assert {e.code for e in raised.value.errors} == {ErrorCode.SCHEMA}


def test_parse_reports_schema_errors_before_value_errors():
    with pytest.raises(InvalidProblemError) as raised:
        parse_uncertain_problem({"schemaVersion": "9.9", "problem": entry().to_dict(),
                                 "uncertainty": {"parameters": [{"name": "nope"}]}})
    assert {e.code for e in raised.value.errors} == {ErrorCode.SCHEMA}


def test_the_wrapper_and_the_embedded_problem_are_validated_separately():
    broken = entry(objectives=(Objective("q", "nope + 1", unit=""),))
    assert validate_uncertain_problem(UncertainProblem(broken)) == []
    assert any(e.code is ErrorCode.UNKNOWN_NAME for e in validate_problem(broken))
    assert validate_uncertain_problem(worst_case()) == []  # the same model over a broken problem
    with pytest.raises(InvalidProblemError) as raised:
        parse_uncertain_problem({"schemaVersion": UNCERTAINTY_SCHEMA_VERSION, "problem": {"id": "entry-door"}})
    assert all(e.code is ErrorCode.SCHEMA for e in raised.value.errors)


# --- capability routing -------------------------------------------------------

CAPS = (UncertaintyCapability("scipy", classes=(UncertaintyClass.DETERMINISTIC,)),
        UncertaintyCapability("saa", classes=(UncertaintyClass.EXPECTATION, UncertaintyClass.CVAR,
                                             UncertaintyClass.MEAN_VARIANCE, UncertaintyClass.CHANCE), max_axes=8),
        UncertaintyCapability("robust-mip", classes=(UncertaintyClass.WORST_CASE,), max_axes=4,
                              bounded_support_required=True))


def test_a_deterministic_problem_is_routable_like_any_other():
    assert [c.id for c in compatible_capabilities(CAPS, classify_uncertainty(
        parse_uncertain_problem(entry().to_dict())))] == ["scipy", "saa", "robust-mip"]


@pytest.mark.parametrize("name,expected", [("expectation", ["saa"]), ("worst-case", ["robust-mip"]),
                                           ("cvar", ["saa"]), ("mean-variance", ["saa"]), ("chance", ["saa"]),
                                           ("dro-expectation", [])])
def test_a_capability_rejects_what_it_cannot_do(name, expected):
    structure = classify_uncertainty(CASES[name][0]())
    assert [c.id for c in compatible_capabilities(CAPS, structure)] == expected


def test_the_axes_and_support_limits_are_part_of_the_match():
    wide = UncertaintyStructure(classes=(UncertaintyClass.WORST_CASE,), axes=5)
    assert CAPS[2].rejection(wide) == "robust-mip takes at most 4 uncertain parameter(s), this has 5"
    assert CAPS[2].rejection(UncertaintyStructure(classes=(UncertaintyClass.WORST_CASE,), axes=4,
                                                  bounded_support=False)) \
        == "robust-mip needs every uncertain law to have bounded support"
    assert CAPS[2].rejection(classify_uncertainty(cvar())) == "robust-mip implements no cvar"
    assert CAPS[1].rejection(classify_uncertainty(worst_case())) == "saa implements no worst_case"
    assert classify_uncertainty(mean_variance()).requires() == "expectation+mean_variance over 1 uncertain parameter(s)"
    assert CAPS[0].accepts(classify_uncertainty(mean_variance())) is False


def test_a_wide_problem_is_limited_by_the_backend_axes():
    four = entry(objectives=entry().objectives + (Objective("burn", "t", unit="s"),
                                                  Objective("shape", "k", unit="")))
    problem = with_model(four,
        parameters=tuple(UncertainParameter(n) for n in ("rho", "cd", "t", "k")),
        sets=(UncertaintySet("gust", "interval", ("rho", "cd", "t", "k"), lower=(1.0, 0.3, 90.0, 1.5),
                             upper=(1.4, 0.4, 110.0, 2.5)),),
        objective_operators=(Operator("q", "worst_case", set="gust"), Operator("mass", "worst_case", set="gust"),
                             Operator("burn", "worst_case", set="gust"), Operator("shape", "worst_case",
                                                                                  set="gust")),
        constraint_operators=(Operator("heat", "worst_case", set="gust"),))
    assert validate_uncertain_problem(problem) == []
    assert classify_uncertainty(problem).axes == 4
    assert [c.id for c in compatible_capabilities(CAPS, classify_uncertainty(problem))] == ["robust-mip"]


def test_an_unbounded_law_is_reported_in_the_structure():
    problem = with_model(entry(), parameters=(UncertainParameter("rho", Distribution("normal", mean=1.2,
                                                                                     sd=0.1)),),
                         objective_operators=(Operator("q", "expectation"),),
                         constraint_operators=(Operator("heat", "expectation"),))
    structure = classify_uncertainty(problem)
    assert structure.bounded_support is False
    assert structure.requires().endswith("with unbounded support")
    assert [c.id for c in compatible_capabilities(CAPS, structure)] == ["saa"]


def test_the_schema_offers_exactly_the_vocabulary_the_module_does():
    schema = load_schema(UNCERTAINTY_SCHEMA)
    for keys, offered in ((("distribution", "kind"), MARGINAL_KINDS), (("uncertaintySet", "kind"), SET_KINDS),
                         (("ambiguitySet", "kind"), AMBIGUITY_KINDS), (("operator", "operator"), OPERATORS)):
        enum = schema["$defs"][keys[0]]["properties"][keys[1]]["enum"]
        assert tuple(enum) == offered or set(enum) == set(offered), (keys, enum)
    assert set(schema["$defs"]["uncertaintySet"]["properties"]["norm"]["enum"]) == {*NORMS, None}
    assert set(schema["$defs"]["ambiguitySet"]["properties"]["moments"]["enum"]) == {"first", "second", None}


def test_the_public_vocabulary_is_the_one_the_schema_offers():
    assert OPERATORS == ("identity", "expectation", "worst_case", "cvar", "mean_variance", "chance",
                         "dro_expectation")
    assert set(OBJECTIVE_OPERATORS) | set(CONSTRAINT_OPERATORS) == set(OPERATORS)
    assert "chance" not in OBJECTIVE_OPERATORS and "mean_variance" not in CONSTRAINT_OPERATORS
    assert set(MARGINAL_KINDS) == {"uniform", "normal", "truncated-normal", "lognormal", "exponential", "empirical"}
    assert SET_KINDS == ("interval", "ellipsoid", "norm-budget")
    assert AMBIGUITY_KINDS == ("moment", "wasserstein", "total-variation")
    assert NORMS == ("l1", "l2", "linf")
    assert SAMPLING_OPERATORS == frozenset({"expectation", "cvar", "mean_variance", "chance", "dro_expectation"})
    assert UNCERTAINTY_SCHEMA == "uncertain-optimization-problem-1.0.json"


def test_constructing_never_validates_and_parsing_does():
    sloppy = UncertaintyModel(parameters=(UncertainParameter("rho", Distribution("uniform", lower=1.0, upper=1.4,
                                                                                 mean=1.1)),),
                              sets=[UncertaintySet("gust", "interval", ["rho"], lower=[1.0], upper=[1.4])])
    assert isinstance(sloppy.parameters, tuple) and isinstance(sloppy.sets[0].names, tuple)
    with pytest.raises(InvalidProblemError) as raised:
        parse_uncertain_problem({"schemaVersion": UNCERTAINTY_SCHEMA_VERSION, "problem": entry().to_dict(),
                                 "uncertainty": json.loads(json.dumps(sloppy.to_dict()))})
    found = {e.code for e in raised.value.errors}
    assert {ErrorCode.MODEL_FIELDS, ErrorCode.UNCOVERED_UNCERTAINTY} <= found


def test_to_dict_is_plain_json():
    document = worst_case().to_dict()
    assert json.loads(json.dumps(document)) == document
    assert document["uncertainty"]["parameters"] == [{"name": "rho", "distribution": None},
                                                     {"name": "cd", "distribution": None}]
    assert document["problem"]["schemaVersion"] == "1.1"
    assert parse_uncertain_problem(document).uncertainty.sets == (GUST,)
