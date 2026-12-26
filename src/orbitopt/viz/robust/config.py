"""Robust Studio configuration: a run spec against the E16-01 uncertainty-aware IR (E16-09).

The configuration *is* the IR: a spec from the UI is folded into the
uncertainty section of the user's problem document, and the resulting wrapped
document is validated by ``parse_uncertain_problem`` — the schema and value
rules of E16-01, never a forked config schema. ``solver_choice`` then reads
the operators back and asks the registry's uncertainty solvers which one
takes them, so a problem no merged solver scores refuses with each solver's
own reason instead of a silent downgrade.
"""
from __future__ import annotations

import copy
import typing
from typing import Any, Mapping

from ...optimization.uncertainty import InvalidProblemError, parse_uncertain_problem

RISK_CRITERIA: dict[str, dict[str, str]] = {
    "expectation": {"label": "Expectation", "operator": "expectation"},
    "worst-case": {"label": "Worst case", "operator": "worst_case"},
    "mean-variance": {"label": "Mean-variance", "operator": "mean_variance"},
    "cvar": {"label": "CVaR", "operator": "cvar"},
    "chance": {"label": "Chance constraints", "operator": "chance"},
    "dro": {"label": "Distributionally robust", "operator": "dro_expectation"},
}
"""The risk criteria the studio can state. Which solver scores one is not listed here: ``solver_choice``
asks the registry's uncertainty solvers, so a problem one cannot take is refused with that solver's reason."""

LIMITS = {"alpha": (0.5, 0.999, 3), "risk_aversion": (0.001, 1000.0, 3), "samples": (32, 8192, 0),
          "budget": (200, 2000000, 0), "seed": (0, 999999, 0)}
"""The lowest and highest value and the decimals of each level and run size, in the form and in a script."""

DEFAULT_LEVEL = 0.9
DEFAULT_RISK_AVERSION = 1.0

LAWS = ("uniform", "normal", "truncated-normal", "lognormal", "exponential")

DEFAULT_SPREAD = 0.1


def default_distribution(nominal: float) -> dict[str, Any]:
    """A uniform on nominal*(1 +/- 10%), widened to +/-1 when the nominal is zero."""
    half = max(DEFAULT_SPREAD * abs(float(nominal)), 1.0) if nominal else 1.0
    return {"kind": "uniform", "lower": float(nominal) - half, "upper": float(nominal) + half}


def uncertainty_section(problem_doc: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build the uncertainty section ``spec`` asks for, over ``problem_doc``'s parameters.

    A spec entry: ``{"name": ..., "distribution": {...} }`` — a full IR
    distribution dict, or omitted for the default uniform. ``criterion`` names
    a key of :data:`RISK_CRITERIA` scored on the first objective; ``constraint``
    names one whose criterion is ``chance``. Set and ambiguity fields are
    derived (interval over the distributions' supports, moment ambiguity) when
    a criterion needs one and the spec does not name it.
    """
    parameters = {p["name"]: p for p in problem_doc.get("parameters", [])}
    entries, names = [], []
    for item in spec.get("uncertain", []):
        name = item["name"]
        if name not in parameters:
            raise KeyError(f"{name!r} is not a parameter of the problem")
        law = item.get("distribution") or default_distribution(parameters[name].get("value", 0.0))
        entries.append({"name": name, "distribution": copy.deepcopy(law)})
        names.append(name)
    section: dict[str, Any] = {"parameters": entries}
    criterion = spec.get("criterion", "expectation")
    if criterion not in RISK_CRITERIA:
        raise KeyError(f"unknown risk criterion {criterion!r}")
    kind = RISK_CRITERIA[criterion]["operator"]
    supports = [(e["distribution"], parameters[e["name"]].get("value", 0.0)) for e in entries]
    lower, upper = _support_bounds(supports, parameters, names)
    set_name = None
    if kind == "worst_case":
        set_name = spec.get("set") or "u0"
        section["sets"] = [dict(spec.get("set_doc") or {"name": set_name, "kind": "interval",
                                                        "names": names, "lower": lower, "upper": upper})]
    if kind == "dro_expectation":
        section["ambiguity_sets"] = [dict(spec.get("ambiguity_doc") or _moment_ambiguity(spec, parameters, names))]
    operator: dict[str, Any] = {"name": spec.get("target") or problem_doc["objectives"][0]["name"],
                                "operator": kind, **_levels(kind, spec)}
    if set_name:
        operator["set"] = set_name
    if kind == "dro_expectation":
        operator["ambiguity"] = (spec.get("ambiguity_doc") or {"name": "p0"})["name"]
    on_constraint = spec.get("constraint")
    if on_constraint:
        operator["name"] = on_constraint
        section["constraint_operators"] = [operator]
    elif kind != "chance":   # a chance criterion with no named constraint bounds every one that reads xi, below
        section["objective_operators"] = [operator]
    _score_other_readers(section, problem_doc, set(names), operator)
    return section


def _score_other_readers(section: dict[str, Any], problem_doc: Mapping[str, Any], names: set[str],
                         template: Mapping[str, Any]) -> None:
    """Score every other item that reads xi under the same criterion, as the IR demands.

    E16-01 refuses to leave an uncertain reading covered by nothing or by
    ``identity``, so an item the user's criterion did not name is scored by
    the same criterion where that operator is legal for its group, and by
    plain expectation where it is not (a chance criterion scores constraints,
    so a reading objective is averaged).
    """
    import re

    from ...optimization.uncertainty import CONSTRAINT_OPERATORS, OBJECTIVE_OPERATORS

    scored = {op["name"] for op in section.get("objective_operators", [])} | \
             {op["name"] for op in section.get("constraint_operators", [])}
    kind = template["operator"]

    def reads(item: Mapping[str, Any]) -> bool:
        expression = item.get("expression")
        text = expression.get("expression", "") if isinstance(expression, Mapping) else str(expression or "")
        return any(re.search(rf"\b{re.escape(n)}\b", text) for n in names)

    def cover(group: str, allowed: tuple[str, ...]) -> None:
        wanted = kind if kind in allowed else "expectation"
        extras = {k: v for k, v in template.items() if k not in ("name", "operator")} \
            if wanted == kind else {}
        # The robust counterpart only masters an attacked objective: a nominal
        # one would double as a constraint row, so a worst-case run must score
        # its objective — which the IR then requires to read an uncertain parameter.
        forced = group == "objective" and kind == "worst_case"
        missing = [dict({"name": item["name"], "operator": wanted}, **extras)
                   for item in problem_doc.get(group + "s", [])
                   if item["name"] not in scored and (forced or reads(item))]
        if missing:
            section[group + "_operators"] = section.get(group + "_operators", []) + missing

    if kind == "worst_case" and not any(reads(item) for item in problem_doc.get("objectives", [])):
        raise ValueError("a worst-case run scores its objective under the set: make the objective read an "
                         "uncertain parameter")
    if kind == "chance" and not any(reads(item) for item in problem_doc.get("constraints", [])):
        constraints = [item["name"] for item in problem_doc.get("constraints", [])]
        why = (f"no constraint ({', '.join(constraints)}) reads an uncertain parameter ({', '.join(sorted(names))})"
               if constraints else "this problem has no constraints")
        raise ValueError(f"a chance criterion bounds how often a constraint is violated, and {why}: tick a "
                         "parameter a constraint reads, or pick a criterion that scores the objective")
    cover("objective", OBJECTIVE_OPERATORS)
    cover("constraint", CONSTRAINT_OPERATORS)


def wrapped_document(problem_doc: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """The IR 1.0 wrapper document for ``problem_doc`` under ``spec``."""
    doc = {"schemaVersion": "1.0", "problem": copy.deepcopy(dict(problem_doc)),
           "uncertainty": uncertainty_section(problem_doc, spec)}
    return doc


def spec_of(document: Mapping[str, Any]) -> dict[str, Any]:
    """The run spec a wrapper document reads as: its laws, and the criterion of its first scored item.

    A spec names one criterion, so a document that scores its items under several does not survive the round
    trip; compare the digests of both wrappers to find out.
    """
    section = document["uncertainty"]
    spec: dict[str, Any] = {"uncertain": [{"name": p["name"], "distribution": p.get("distribution")}
                                          for p in section.get("parameters") or []]}
    chance = [op for op in section.get("constraint_operators") or [] if op["operator"] == "chance"]
    scored = next(iter(chance or section.get("objective_operators") or section.get("constraint_operators") or []), {})
    spec["criterion"] = next((key for key, c in RISK_CRITERIA.items() if c["operator"] == scored.get("operator")),
                             "expectation")
    if scored.get("epsilon") is not None:
        spec["alpha"] = 1.0 - float(scored["epsilon"])
    spec.update({key: float(scored[key]) for key in ("alpha", "risk_aversion") if scored.get(key) is not None})
    return spec


def validate_wrapped(document: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """``parse_uncertain_problem`` as a boundary check: the problem or the error list, never both."""
    try:
        return parse_uncertain_problem(document), []
    except InvalidProblemError as exc:
        return None, [f"{e.path}: {e.message}" for e in exc.errors]


def solver_choice(document: Mapping[str, Any]) -> str:
    """The id of the registered solver that scores the wrapper document's operators.

    Every solver that publishes an uncertainty capability is asked, by its own
    ``uncertainty_rejection``, whether it takes this wrapper: the strongest
    convergence claim first, then the fewest uncertainty classes. So a worst
    case goes to the exact counterpart, an expectation to SAA before the risk
    solver, and ``orbitopt.robust-surrogate`` (which never claims convergence)
    only when nothing else takes it. ``ValueError`` carries every solver's
    reason when none does; ``InvalidProblemError`` the IR's when the document
    is invalid.
    """
    from ...optimization.classify import classify
    from ...optimization.solvers.base import Convergence
    from ...optimization.uncertainty import UncertaintyClass, classify_uncertainty

    up, errors = validate_wrapped(document)
    if errors:
        raise InvalidProblemError(list(_errors(document, errors)))
    structure = classify_uncertainty(up)
    if UncertaintyClass.DETERMINISTIC in structure.classes:
        raise ValueError("the problem carries no uncertain operator; run it through the Optimize workspace")
    deterministic = classify(up.problem)
    strength = typing.get_args(Convergence)
    ranked = sorted(_uncertainty_solvers(), key=lambda pair: (
        strength.index(pair[0].capability.convergence), len(pair[1].classes), pair[0].capability.solver_id))
    refusals = []
    for solver, uncertainty in ranked:
        own = getattr(solver, "uncertainty_rejection", None)
        if own is None:   # the counterpart, whose capability refuses every deterministic structure by design
            why = solver.capability.unavailable_reason or uncertainty.rejection(structure)
        else:
            why = solver.capability.unavailable_reason or solver.capability.rejection(deterministic) or own(up)
        if why is None:
            return solver.capability.solver_id
        refusals.append(why)
    raise ValueError("no merged solver scores this problem: " + "; ".join(refusals))


def _uncertainty_solvers() -> list[tuple[Any, Any]]:
    """``(solver, uncertainty capability)`` for every registered solver that scores uncertainty.

    The robust counterpart publishes no ``UNCERTAINTY``; it takes worst_case
    operators only (``robust._require_worst_case``), which is what it gets here.
    """
    from ...optimization.robust import SOLVER_ID as COUNTERPART
    from ...optimization.solvers.registry import default_registry
    from ...optimization.uncertainty import UncertaintyCapability, UncertaintyClass

    registry = default_registry()
    pairs = []
    for capability in registry.capabilities():
        solver = registry.get(capability.solver_id)
        uncertainty = UncertaintyCapability(COUNTERPART, classes=(UncertaintyClass.WORST_CASE,)) \
            if capability.solver_id == COUNTERPART else getattr(solver, "UNCERTAINTY", None)
        if uncertainty is not None:
            pairs.append((solver, uncertainty))
    return pairs


def criteria_of(document: Mapping[str, Any]) -> list[dict[str, str]]:
    """One row per operator the document declares: its label and target."""
    up, errors = validate_wrapped(document)
    if errors:
        return []
    labels = {c["operator"]: c["label"] for c in RISK_CRITERIA.values()}
    return [{"label": labels.get(op.operator, op.operator), "target": op.name}
            for op in list(up.uncertainty.objective_operators) + list(up.uncertainty.constraint_operators)]


def _levels(kind: str, spec: Mapping[str, Any]) -> dict[str, float]:
    """The level fields the IR requires of ``kind``, from the spec or the page's defaults.

    The page's one level is ``alpha``: the CVaR tail level, and for a chance
    criterion the probability the constraint holds, so ``epsilon = 1 - alpha``.
    """
    def given(key: str, default: float) -> float:
        return float(spec[key]) if spec.get(key) is not None else default

    alpha = given("alpha", DEFAULT_LEVEL)
    return {"cvar": {"alpha": alpha}, "chance": {"epsilon": given("epsilon", 1.0 - alpha)},
            "mean_variance": {"risk_aversion": given("risk_aversion", DEFAULT_RISK_AVERSION)}}.get(kind, {})


def _moment_ambiguity(spec: Mapping[str, Any], parameters: Mapping[str, Any], names: list[str]) -> dict[str, Any]:
    """A first-moment ambiguity set: every law whose means sit within ``mean_radius`` of the declared laws' means.

    The default radius is ``DEFAULT_SPREAD`` of the narrowest axis's support
    width, so it scales with the parameters' own units.
    """
    means, widths = [], []
    for name in names:
        law = next(s["distribution"] for s in spec["uncertain"] if s["name"] == name)
        means.append(_law_mean(law, parameters[name].get("value", 0.0)))
        (low,), (high,) = _support_bounds([(law, parameters[name].get("value", 0.0))], parameters, [name])
        widths.append(high - low)
    radius = float(spec.get("mean_radius") or DEFAULT_SPREAD * min(widths))
    return {"name": "p0", "kind": "moment", "names": names, "mean": means, "mean_radius": radius}


def _law_mean(law: Mapping[str, Any], nominal: float) -> float:
    kind = law.get("kind")
    if kind == "uniform":
        return (float(law["lower"]) + float(law["upper"])) / 2.0
    if kind in ("normal", "truncated-normal"):
        return float(law["mean"])
    if kind == "lognormal":
        return float(law["median"])
    if kind == "exponential":
        return 1.0 / float(law["rate"])
    if kind == "empirical":
        samples = [s for s in law.get("samples") or [] if s is not None]
        return sum(float(s) for s in samples) / len(samples) if samples else float(nominal)
    return float(nominal)


def _support_bounds(supports, parameters: Mapping[str, Any], names: list[str]) -> tuple[list[float], list[float]]:
    lower, upper = [], []
    for law, nominal in supports:
        kind = law.get("kind")
        if kind in ("uniform", "truncated-normal") and law.get("lower") is not None:
            lower.append(float(law["lower"]))
            upper.append(float(law["upper"]))
        else:
            half = max(abs(float(nominal)) * DEFAULT_SPREAD, 1.0)
            lower.append(float(nominal) - half)
            upper.append(float(nominal) + half)
    return lower, upper


def _errors(document, messages):
    from ...optimization.errors import ErrorCode, ProblemError
    for message in messages:
        path, _, text = message.partition(": ")
        yield ProblemError(ErrorCode.SCHEMA, path or "/", text)
