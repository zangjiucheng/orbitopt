"""The project as one editable text: the Script node of the Optimize workbench.

A script is YAML and holds what the resource editors hold: the problem (or the statement it is
still to be compiled from), its uncertainty and the solver setup. It is no second language. The
problem's fields are those of the optimization IR, the uncertainty's those of the uncertainty IR,
and the same validators judge them. Fields at their default value are left out.

:func:`render` writes the text, :func:`parse` reads it back or raises :class:`ScriptError` with
line numbers, and :func:`edits_between` turns a changed problem into the recorded edits a replay
applies, so a script edit keeps the compile record as a table edit does. The model connection is
an app preference and is never part of a script.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import yaml

from orbitopt.viz.optimize.editing import NUMERIC, OWNED, SECTIONS, Edit, validate_doc
from orbitopt.viz.robust.config import LIMITS, RISK_CRITERIA, validate_wrapped, wrapped_document

FORMAT = "orbitopt.optimize/1"
SIZES = {"samples": 384, "budget": 200000, "seed": 0}
"""The run sizes of a robust pair and their defaults."""
LEVEL_OF = {"cvar": "alpha", "chance": "alpha", "mean-variance": "risk_aversion"}
"""The one level each criterion reads; the others read none."""
_EXTRA = ("target", "constraint", "epsilon", "mean_radius", "set", "set_doc", "ambiguity_doc")
"""Fields of a stored run spec that the Uncertainty form keeps but does not show."""
_ITEM: dict[str, dict[str, Any]] = {
    "variables": {"kind": "continuous", "lower": None, "upper": None, "choices": [], "unit": "", "initial": None,
                  "description": ""},
    "parameters": {"unit": "", "description": ""},
    "objectives": {"sense": "minimize", "unit": "", "origin": "user", "description": ""},
    "constraints": {"unit": "", "origin": "user", "locked": True, "description": ""},
}
_BUDGET = {"max_evaluations": None, "max_iterations": None, "max_wall_s": None, "max_tokens": None}
_VERIFICATION = {"required": ["solver_converged", "constraints_satisfied", "independently_verified"],
                 "independent_methods": ["analytical", "reference_solution", "alternate_solver"],
                 "constraint_tol": 1e-06, "objective_rtol": 1e-06, "optimality_gap": 0.0001}
_TOP: dict[str, Any] = {"schemaVersion": "1.1", "title": "", "description": "", "budget": _BUDGET,
                        "verification": _VERIFICATION, "metadata": {}, **{s: [] for s in SECTIONS}}
_ORDER = ("schemaVersion", "id", "title", "description", *SECTIONS, "budget", "verification", "metadata")
_ITEM_ORDER = ("name", "kind", "expression", "sense", "rhs", "value", "lower", "upper", "choices", "initial", "unit")


class ScriptError(ValueError):
    """Why a script cannot be applied: ``errors`` are ``(line, message)``, the line ``None`` when there is none."""

    def __init__(self, errors: Sequence[tuple[int | None, str]]):
        self.errors = tuple(errors)
        super().__init__("; ".join(f"line {line}: {text}" if line else text for line, text in self.errors))


@dataclass(frozen=True)
class Script:
    """What a script says. ``spec`` is a run spec of :mod:`orbitopt.viz.robust.config`, ``None`` without uncertainty;
    ``solver`` holds :data:`SIZES` with one, and the agent's ``planner`` and ``seed`` without."""

    problem: Mapping[str, Any] | None = None
    statement: str = ""
    spec: Mapping[str, Any] | None = None
    solver: Mapping[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------- the YAML
class _Loader(yaml.SafeLoader):
    """Safe YAML without its traps: ``1e-6`` is a number, ``no`` is a name, a key given twice is an error."""

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise yaml.constructor.ConstructorError(None, None, "aliases (*name) are not supported",
                                                    self.peek_event().start_mark)
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _value in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.tag != "tag:yaml.org,2002:str":
                raise yaml.constructor.ConstructorError(None, None, "a field name must be text", key.start_mark)
            if key.value in seen:
                raise yaml.constructor.ConstructorError(None, None, f"{key.value} is given twice", key.start_mark)
            seen.add(key.value)
        return super().construct_mapping(node, deep=deep)


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


_NUMBER = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
for _cls in (_Loader, _Dumper):
    _cls.yaml_implicit_resolvers = {}
    # the first match wins, so an integer is tried before a number
    _cls.add_implicit_resolver("tag:yaml.org,2002:null", re.compile(r"^(?:~|null|)$"), ["~", "n", ""])
    _cls.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$"), ["t", "f"])
    _cls.add_implicit_resolver("tag:yaml.org,2002:int", re.compile(r"^[-+]?(?:0|[1-9][0-9]*)$"), list("-+0123456789"))
    _cls.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(f"^{_NUMBER}$"), list("-+.0123456789"))
_Dumper.add_representer(str, lambda dumper, text: dumper.represent_scalar(
    "tag:yaml.org,2002:str", text, style="|" if "\n" in text else None))


def read_yaml(text: str) -> tuple[yaml.Node | None, Any]:
    """The nodes of ``text``, for :func:`line_of`, and what it says; :class:`ScriptError` when it is no YAML."""
    try:
        loader = _Loader(text)
        try:
            root = loader.get_single_node()
            return root, None if root is None else loader.construct_document(root)
        finally:
            loader.dispose()
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        what = getattr(exc, "problem", None) or str(exc)
        if "chomping" in what:
            what = "text that starts with > needs quotes, as in sense: '>='"
        raise ScriptError([(None if mark is None else mark.line + 1, f"not readable as YAML: {what}")]) from None
    except (ValueError, RecursionError) as exc:
        raise ScriptError([(None, f"not readable as YAML: {exc}")]) from None


def write_yaml(part: Mapping[str, Any]) -> str:
    return yaml.dump(part, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=76)


def line_of(node: yaml.Node | None, path: str) -> int | None:
    """The line of the JSON pointer ``path`` under ``node``, or of the deepest part of it the text has."""
    if node is None:
        return None
    line = node.start_mark.line + 1
    for part in path.strip("/").split("/"):
        if isinstance(node, yaml.MappingNode):
            pair = next(((k, v) for k, v in node.value if k.value == part), None)
            if pair is None:
                break
            line, node = pair[0].start_mark.line + 1, pair[1]
        elif isinstance(node, yaml.SequenceNode) and part.isdigit() and int(part) < len(node.value):
            node = node.value[int(part)]
            line = node.start_mark.line + 1
        else:
            break
    return line


# ------------------------------------------------------------------------------------------------- problems
def expand(problem: Mapping[str, Any]) -> dict[str, Any]:
    """The document with every optional field written out and its numbers as the tables store them."""
    out = {**copy.deepcopy(_TOP), **copy.deepcopy(dict(problem))}
    for key in ("budget", "verification"):
        if isinstance(out[key], Mapping):
            out[key] = {**copy.deepcopy(_TOP[key]), **out[key]}
    for section in SECTIONS:
        if isinstance(out[section], list):
            out[section] = [_expand_item(section, item) if isinstance(item, Mapping) else item
                            for item in out[section]]
    return out


def _expand_item(section: str, item: Mapping[str, Any]) -> dict[str, Any]:
    out = {**copy.deepcopy(_ITEM[section]), **item}
    return {k: float(v) if k in NUMERIC and type(v) is int else v for k, v in out.items()}


def _short(problem: Mapping[str, Any]) -> dict[str, Any]:
    """The inverse of :func:`expand`, in reading order: no field at its default."""
    full = expand(problem)
    out: dict[str, Any] = {}
    for key in (*_ORDER, *(k for k in full if k not in _ORDER)):
        value = full.get(key)
        if key in SECTIONS and isinstance(value, list):
            value = [_short_item(key, item) if isinstance(item, Mapping) else item for item in value]
        elif key in ("budget", "verification") and isinstance(value, Mapping):
            value = {k: v for k, v in value.items() if v != _TOP[key].get(k, ...)}
            if not value:
                continue
        if key in full and value != _TOP.get(key, ...):
            out[key] = value
    return out


def _short_item(section: str, item: Mapping[str, Any]) -> dict[str, Any]:
    keys = (*(k for k in _ITEM_ORDER if k in item), *(k for k in item if k not in _ITEM_ORDER))
    return {k: item[k] for k in keys if item[k] != _ITEM[section].get(k, ...)}


def edits_between(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[Edit]:
    """The edits that turn ``old`` into ``new``. An item they change becomes the user's, as in the tables."""
    old, new = expand(old), expand(new)
    edits = [Edit("set", "problem", field=key, value=new.get(key))
             for key in {**old, **new} if key not in SECTIONS and old.get(key) != new.get(key)]
    for section in SECTIONS:
        have, want = list(old[section]), new[section]
        names = [item["name"] for item in want]
        for i in reversed(range(len(have))):
            if have[i].get("name") not in names:
                edits.append(Edit("remove", section, i))
                del have[i]
        if [item["name"] for item in have] != names[:len(have)]:       # another order: write the section again
            edits += [Edit("remove", section, i) for i in reversed(range(len(have)))]
            have = []
        for i, item in enumerate(want):
            if i < len(have):
                changed = [k for k in {**have[i], **item} if have[i].get(k) != item.get(k)]
            else:
                edits.append(Edit("add", section, value=item))
                changed = [k for k in OWNERSHIP if section in OWNED and k in item and item[k] != _ITEM[section][k]]
            edits += [Edit("set", section, i, k, item.get(k)) for k in sorted(changed, key=OWNERSHIP.__contains__)]
    return edits


OWNERSHIP = ("origin", "locked")
"""Set after an item's other fields, whose edits claim the item for the user."""


# ------------------------------------------------------------------------------------------------- the text
def render(script: Script, *, stages: Sequence[str] = (), compiled_from: str = "") -> str:
    """The text of ``script``. ``stages`` and the statement ``compiled_from`` go in as comments."""
    head = ["# The project as text. Change it and click Apply script; the other editors follow."]
    if stages:
        head.append(f"# A run goes through: {', '.join(stages)}.")
    if script.problem is not None and compiled_from.strip():
        head += ["#", "# Compiled from this statement:", *(f"#   {t}".rstrip() for t in compiled_from.splitlines())]
    parts: list[dict[str, Any]] = [{"script": FORMAT}]
    if script.problem is None:
        parts.append({"statement": script.statement})
    else:
        parts.append({"problem": _short(script.problem)})
    if script.spec is not None:
        spec = script.spec
        parts.append({"uncertainty": {
            "criterion": spec["criterion"], **{k: spec[k] for k in (LEVEL_OF.get(spec["criterion"]), *_EXTRA)
                                               if k in spec},
            "parameters": [dict(u) for u in spec["uncertain"]]}})
    parts.append({"solver": dict(script.solver)})
    return "\n".join(head) + "\n" + "\n".join(map(write_yaml, parts))


def parse(text: str) -> Script:
    """Read and validate a whole script; :class:`ScriptError` lists what is wrong and where."""
    root, data = read_yaml(text)

    def refuse(path: str, message: str):
        raise ScriptError([(line_of(root, path), message)])

    def fields(path: str, value: Any, allowed: Sequence[str]) -> dict[str, Any]:
        if not isinstance(value, dict):
            refuse(path, f"{path.strip('/') or 'a script'} must hold fields, each as name: value")
        for key in value:
            if key not in allowed:
                refuse(f"{path}/{key}", f"unknown field {key}; {path.strip('/') or 'a script'} takes "
                                        f"{', '.join(allowed)}")
        return value

    data = fields("", data, ("script", "statement", "problem", "uncertainty", "solver"))
    if data.get("script") != FORMAT:
        refuse("/script", f"a script starts with the line script: {FORMAT}")
    problem, statement = data.get("problem"), data.get("statement") or ""
    if not isinstance(statement, str):
        refuse("/statement", "statement must be text")
    if problem is not None and statement:
        refuse("/statement", "give a statement or a problem, not both: the problem is what the statement compiles to")
    if problem is not None:
        if not isinstance(problem, dict):
            refuse("/problem", "problem must hold fields, each as name: value")
        problem = expand(problem)
        _problem, issues = validate_doc(problem)
        if issues:
            raise ScriptError([(line_of(root, f"/problem{i.path}"), f"{i.path or 'problem'}: {i.message}")
                               for i in issues])
    spec = None
    if data.get("uncertainty") is not None:
        if problem is None:
            refuse("/uncertainty", "an uncertainty needs a problem")
        spec = _spec(fields("/uncertainty", data["uncertainty"],
                            ("criterion", "alpha", "risk_aversion", "parameters", *_EXTRA)), problem, refuse, root)
    allowed = {"planner": "rule", "seed": 0} if spec is None else SIZES
    given = data.get("solver")
    solver = {**allowed, **fields("/solver", {} if given is None else given, tuple(allowed))}
    if solver.get("planner", "rule") not in ("rule", "llm"):
        refuse("/solver/planner", "planner must be rule or llm")
    for key in solver:
        if key != "planner" and (type(solver[key]) is not int or solver[key] < 0):
            refuse(f"/solver/{key}", f"{key} must be a whole number, 0 or more")
        if spec is not None:
            _within(key, solver[key], f"/solver/{key}", refuse)
    return Script(problem, statement, spec, solver)


def _within(key: str, value: float, path: str, refuse) -> None:
    low, high, decimals = LIMITS[key]
    if not low <= value <= high:
        refuse(path, f"{key} must be from {low} to {high}")
    if round(value, decimals) != value:
        refuse(path, f"{key} takes {decimals} decimals")


def _spec(section: dict[str, Any], problem: Mapping[str, Any], refuse, root) -> dict[str, Any]:
    """The run spec of an uncertainty section, checked by the uncertainty IR."""
    criterion = section.get("criterion", "expectation")
    if criterion not in RISK_CRITERIA:
        refuse("/uncertainty/criterion", f"unknown criterion {criterion}; take one of {', '.join(RISK_CRITERIA)}")
    level = LEVEL_OF.get(criterion)
    for key in ("alpha", "risk_aversion"):
        if key in section and key != level:
            refuse(f"/uncertainty/{key}", f"the criterion {criterion} reads no {key}")
        if key in section and type(section[key]) not in (int, float):
            refuse(f"/uncertainty/{key}", f"{key} must be a number")
        if key in section:
            _within(key, section[key], f"/uncertainty/{key}", refuse)
    entries, known = section.get("parameters"), [p["name"] for p in problem["parameters"]]
    if not isinstance(entries, list) or not entries:
        refuse("/uncertainty/parameters", "name at least one uncertain parameter")
    names = []
    for i, entry in enumerate(entries):
        path = f"/uncertainty/parameters/{i}"
        if not isinstance(entry, dict) or not set(entry) <= {"name", "distribution"} or "name" not in entry:
            refuse(path, "an uncertain parameter takes a name and a distribution")
        if entry["name"] not in known:
            refuse(path, f"{entry['name']} is not a parameter of the problem")
        if entry["name"] in names:
            refuse(path, f"{entry['name']} is given twice")
        if entry.get("distribution") is not None and not isinstance(entry["distribution"], dict):
            refuse(f"{path}/distribution", "a distribution takes a kind and its numbers")
        names.append(entry["name"])
    spec = {k: v for k, v in section.items() if k != "parameters"}
    spec.update(criterion=criterion, uncertain=entries)
    if level:
        spec.setdefault(level, 0.9 if level == "alpha" else 1.0)
    try:
        _wrapped, errors = validate_wrapped(wrapped_document(problem, spec))
    except KeyError as exc:
        refuse("/uncertainty", f"{exc.args[0]} is missing")
    except (TypeError, ValueError, AttributeError) as exc:
        refuse("/uncertainty", str(exc))
    if errors:
        found = [error.partition(": ") for error in errors]
        raise ScriptError([(line_of(root, path), f"{path}: {text}") for path, _, text in found])
    return spec
