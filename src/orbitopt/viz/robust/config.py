"""Robust Studio configuration: a run spec against the E16-01 uncertainty-aware IR (E16-09).

The configuration *is* the IR: a spec from the UI is folded into the
uncertainty section of the user's problem document, and the resulting wrapped
document is validated by ``parse_uncertain_problem`` — the schema and value
rules of E16-01, never a forked config schema. ``solver_choice`` then reads
the operators back and names the solver that must score them, so a criterion
no merged solver implements (CVaR, chance, DRO until E16-05 and E16-07 merge)
refuses with the IR's own words instead of a silent downgrade.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

from ...optimization.uncertainty import InvalidProblemError, parse_uncertain_problem

RISK_CRITERIA: dict[str, dict[str, str]] = {
    "expectation": {"label": "Expectation", "operator": "expectation", "solver": "orbitopt.saa",
                    "status": "available"},
    "worst-case": {"label": "Worst case", "operator": "worst_case", "solver": "robust-counterpart",
                   "status": "available"},
    "mean-variance": {"label": "Mean-variance", "operator": "mean_variance", "solver": "orbitopt.saa",
                      "status": "available"},
    "cvar": {"label": "CVaR", "operator": "cvar", "solver": "orbitopt.saa", "status": "waiting: E16-05"},
    "chance": {"label": "Chance constraints", "operator": "chance", "solver": "orbitopt.saa",
               "status": "waiting: E16-05"},
    "dro": {"label": "Distributionally robust", "operator": "dro_expectation", "solver": "dro",
            "status": "waiting: E16-07"},
}
"""The risk criteria the studio can state; ``status`` says which merged solver scores each."""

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
                                "operator": kind}
    for key in ("alpha", "risk_aversion"):
        if spec.get(key) is not None:
            operator[key] = float(spec[key])
    if set_name:
        operator["set"] = set_name
    if kind == "dro_expectation":
        operator["ambiguity"] = (spec.get("ambiguity_doc") or {"name": "p0"})["name"]
    on_constraint = spec.get("constraint")
    if on_constraint:
        operator["name"] = on_constraint
        section["constraint_operators"] = [operator]
    else:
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
        missing = [dict({"name": item["name"], "operator": wanted}, **extras)
                   for item in problem_doc.get(group + "s", [])
                   if item["name"] not in scored and (reads(item) or forced(item))]
        if missing:
            section[group + "_operators"] = section.get(group + "_operators", []) + missing

        def forced(item: Mapping[str, Any]) -> bool:
            # The robust counterpart only masters an attacked objective: a
            # nominal one would double as a constraint row, so a worst-case
            # run must score its objective — which the IR then requires to
            # read an uncertain parameter.
            return group == "objective" and kind == "worst_case"

    if kind == "worst_case" and not any(reads(item) for item in problem_doc.get("objectives", [])):
        raise KeyError("a worst-case run scores its objective under the set: make the objective read an "
                       "uncertain parameter")
    cover("objective", OBJECTIVE_OPERATORS)
    cover("constraint", CONSTRAINT_OPERATORS)


def wrapped_document(problem_doc: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """The IR 1.0 wrapper document for ``problem_doc`` under ``spec``."""
    doc = {"schemaVersion": "1.0", "problem": copy.deepcopy(dict(problem_doc)),
           "uncertainty": uncertainty_section(problem_doc, spec)}
    return doc


def validate_wrapped(document: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """``parse_uncertain_problem`` as a boundary check: the problem or the error list, never both."""
    try:
        return parse_uncertain_problem(document), []
    except InvalidProblemError as exc:
        return None, [f"{e.path}: {e.message}" for e in exc.errors]


def solver_choice(document: Mapping[str, Any]) -> str:
    """The solver id that must score the wrapper document's operators, or a ``KeyError`` naming why."""
    up, errors = validate_wrapped(document)
    if errors:
        raise InvalidProblemError(list(_errors(document, errors)))
    wanted = {op.operator for op in up.uncertainty.objective_operators} | \
             {op.operator for op in up.uncertainty.constraint_operators}
    if "worst_case" in wanted:
        return "robust-counterpart"
    if wanted & {"expectation", "mean_variance", "cvar", "chance", "dro_expectation"}:
        return "orbitopt.saa" if wanted & {"expectation", "mean_variance", "cvar", "chance"} else "dro"
    raise KeyError("the problem carries no uncertain operator; run it through the Optimize workspace")


def criteria_of(document: Mapping[str, Any]) -> list[dict[str, str]]:
    """One row per operator the document declares: label, target, and whether a merged solver can run it."""
    up, errors = validate_wrapped(document)
    if errors:
        return []
    rows = []
    for op in list(up.uncertainty.objective_operators) + list(up.uncertainty.constraint_operators):
        info = next((c for c in RISK_CRITERIA.values() if c["operator"] == op.operator), None)
        rows.append({"label": info["label"] if info else op.operator, "target": op.name,
                     "status": info["status"] if info else "unknown"})
    return rows


def _moment_ambiguity(spec: Mapping[str, Any], parameters: Mapping[str, Any], names: list[str]) -> dict[str, Any]:
    """A moment ambiguity set: empirical law means, ``mean_radius``/``cov_radius`` from the spec."""
    means = []
    for name in names:
        law = next(s["distribution"] for s in spec["uncertain"] if s["name"] == name)
        means.append(_law_mean(law, parameters[name].get("value", 0.0)))
    radius = float(spec.get("mean_radius", DEFAULT_SPREAD))
    return {"name": "p0", "kind": "moment", "names": names, "mean": means,
            "mean_radius": radius, "cov_radius": float(spec.get("cov_radius", radius))}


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
