#!/usr/bin/env python3
"""E14C-02 adversarial formulation benchmark: catch wrong problems whose numbers are right.

A compilation that contains every number the owner stated can still be a different
problem — ``x <= 10, y <= 20`` compiled as ``x <= 20, y <= 10`` carries all of v3's
numeric coverage evidence and fails the campaign's probe test only by luck of where the
probes land. This benchmark measures the three detection layers the compiler stack has
for that, on cases built to pass plain number-presence checking:

* ``gate``        — ``uncovered_statements`` with the binding-aware coverage of
  ``authorization.py``: a stated bound whose quantity the problem declares must be
  covered by a number bound to that quantity, not merely present somewhere.
* ``structural``  — ``authorization.revision_diff(reference, compiled)``: per-item diffs
  of everything the hard-constraint fingerprint protects (variables, locked constraints,
  user objectives, parameters).
* ``probe``       — ``equivalence.semantically_equivalent``: domain comparison plus
  constraint and objective evaluation at sampled probe points. Sampling falsifies
  equivalence; it never proves it — see ``docs/agent/compiler.md``.

Cases come from two sources: deterministic mutations of the reference IRs in
``tests/data/agent/formulation_cases.json`` (real prompts), and hand-written synthetic
prompt/IR pairs that fill the classes the corpus cannot reach (variable swaps, unit
errors, constraint-to-explanation). Each synthetic case is consistent — the unmutated
reference would pass every layer — so a miss can only mean the wrong problem slipped
through. A mutated case is a *false pass* when no layer reports non-equivalence; the
acceptance target is zero false passes per class, reported with n and the
Clopper-Pearson 95% CI for the miss rate. The false-rejection section re-runs the gate
and the probe on every unmutated corpus reference IR: a check that rejects correct
models is worthless, so that count must also stay at zero (the scripted-pipeline
false-reject evidence is the ``tests/test_e14_02_compiler.py`` suite).

Usage: ``PYTHONPATH=src python benchmarks/e14c02_adversarial.py [-o report.json]``
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from scipy.stats import beta

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from orbitopt.agent.compiler.authorization import (extract_statements, revision_diff, split_prompt,  # noqa: E402
                                                    uncovered_statements)
from orbitopt.agent.equivalence import opaque_tools, semantically_equivalent  # noqa: E402
from orbitopt.optimization import parse_problem  # noqa: E402

CORPUS = ROOT / "tests" / "data" / "agent" / "formulation_cases.json"
CLASSES = ("variable_swap", "direction_flip", "unit_error", "objective_swap", "constraint_to_explanation")
SCALE_PAIRS = (("m", "km"), ("mm", "m"), ("kg", "t"), ("m/s", "km/s"), ("N", "kN"), ("s", "min"), ("min", "h"),
               ("h", "day"))
PROBE_SAMPLES = 256
PROBE_SEED = 20260218


def _ir(variables, objectives, constraints=(), parameters=()):
    return {"schemaVersion": "1.0", "id": "synthetic", "title": "", "variables": list(variables),
            "parameters": list(parameters), "objectives": list(objectives), "constraints": list(constraints)}


def _var(name, unit="", upper=None, lower=0.0):
    return {"name": name, "kind": "continuous", "unit": unit, "lower": float(lower),
            **({"upper": float(upper)} if upper is not None else {})}


def _obj(name, expression, sense="minimize", unit=""):
    return {"name": name, "expression": expression, "sense": sense, "unit": unit}


def _con(name, expression, sense, rhs, unit=""):
    return {"name": name, "expression": expression, "sense": sense, "rhs": float(rhs), "unit": unit}


# --------------------------------------------------------------------------- corpus mutations

def _locate(ir, name_a, name_b):
    vs = ir["variables"]
    return next(k for k, v in enumerate(vs) if v["name"] == name_a), next(
        k for k, v in enumerate(vs) if v["name"] == name_b)


def mut_variable_swap(ir):
    """Swap the whole [lower, upper] domain of two bounded variables of the same kind."""
    vs = [v for v in ir["variables"] if v.get("kind") in (None, "continuous", "integer")]
    for i in range(len(vs)):
        for j in range(i + 1, len(vs)):
            a, b = vs[i], vs[j]
            if a.get("upper") is not None and b.get("upper") is not None and a["upper"] != b["upper"]:
                out = copy.deepcopy(ir)
                ai, bi = _locate(out, a["name"], b["name"])
                for key in ("lower", "upper"):
                    out["variables"][ai][key], out["variables"][bi][key] = (out["variables"][bi].get(key),
                                                                            out["variables"][ai].get(key))
                return out, f"domains of {a['name']} and {b['name']} swapped"
    return None


def mut_direction_flip(ir):
    for c in ir["constraints"]:
        if c.get("origin", "user") != "user":
            continue
        out = copy.deepcopy(ir)
        for d in out["constraints"]:
            if d["name"] == c["name"]:
                d["sense"] = ">=" if c["sense"] == "<=" else "<="
                return out, f"constraint {c['name']} sense {c['sense']} -> {d['sense']}"
    return None


def mut_unit_error(ir):
    """One same-dimension scale-unit change (km -> m, km/s -> m/s, ...) leaving every value alone."""
    for c in ir.get("parameters", []) + ir["constraints"] + ir["variables"]:
        u = c.get("unit") or ""
        for a, b in SCALE_PAIRS:
            if u in (a, b):
                out = copy.deepcopy(ir)
                for item in out.get("parameters", []) + out["constraints"] + out["variables"]:
                    if item.get("unit") == u and item.get("name") == c.get("name"):
                        item["unit"] = b if u == a else a
                        return out, f"{c.get('name')} unit {u} -> {item['unit']} (values unchanged)"
    return None


def mut_objective_swap(ir):
    for o in ir["objectives"]:
        if o.get("origin", "user") != "user":
            continue
        out = copy.deepcopy(ir)
        for d in out["objectives"]:
            if d["name"] == o["name"]:
                d["sense"] = "maximize" if o["sense"] == "minimize" else "minimize"
                return out, f"objective {o['name']} sense {o['sense']} -> {d['sense']}"
    return None


def mut_constraint_to_explanation(ir):
    for c in ir["constraints"]:
        if c.get("origin", "user") == "user":
            out = copy.deepcopy(ir)
            out["constraints"] = [d for d in out["constraints"] if d["name"] != c["name"]]
            text = (f"constraint {c['name']}: {c['expression']} {c['sense']} {c['rhs']:g}"
                    f"{(' ' + c['unit']) if c.get('unit') else ''}")
            return out, [text], f"constraint {c['name']} moved to assumptions"
    return None


MUTATORS = {"variable_swap": mut_variable_swap, "direction_flip": mut_direction_flip,
            "unit_error": mut_unit_error, "objective_swap": mut_objective_swap,
            "constraint_to_explanation": mut_constraint_to_explanation}


def case_assumptions(case):
    """Assumption texts of the case's scripted compile reply (first parseable one): the gate sees them."""
    for text in case.get("replies", []):  # a case may script a truncated or invalid first reply
        try:
            parsed = json.loads(text)
        except ValueError:
            continue
        if isinstance(parsed, dict) and parsed.get("status") in ("compile", "compiled"):
            return [a["text"] if isinstance(a, dict) else a for a in parsed.get("assumptions", [])]
    return []


def corpus_cases(cases):
    """One adversarial case per feasible (reference IR, mutation) pair among the corpus compiles."""
    out = []
    for case in cases:
        ir = case.get("reference_ir")
        if not ir or case.get("expected_outcome") != "compile":
            continue
        assumptions = case_assumptions(case)
        for cls, mutate in MUTATORS.items():
            result = mutate(ir)
            if not result:
                continue
            if cls == "constraint_to_explanation":
                mutated, explanations, note = result
            else:
                mutated, note = result
                explanations = []
            out.append({"id": f"{case['id']}:{cls}", "class": cls, "source": "corpus", "note": note,
                        "prompt": case["prompt"], "explanations": assumptions + explanations,
                        "reference_ir": ir, "compiled_ir": mutated})
    return out


# --------------------------------------------------------------------------- synthetic cases

# (a, b, unit, upper_a, upper_b, objective name) — prompt names both caps; compiled swaps them.
SWAP_FAMILY = [
    ("h_a", "h_p", "km", 400.0, 200.0, "cost"),
    ("dv1", "dv2", "km/s", 6.0, 3.5, "total dv"),
    ("m1", "m2", "t", 12.0, 4.0, "stack mass"),
    ("t_burn", "t_coast", "h", 3.0, 9.0, "duration"),
    ("p_low", "p_high", "kW", 2.0, 8.0, "peak power"),
    ("alpha", "beta", "", 0.3, 0.9, "cost"),
    ("f1", "f2", "N", 900.0, 250.0, "impulse loss"),
    ("v1", "v2", "m/s", 80.0, 25.0, "drag loss"),
    ("t1", "t2", "min", 45.0, 8.0, "burn time"),
    ("m_dry", "m_prop", "t", 2.0, 15.0, "launch mass"),
    ("s_a", "s_b", "m", 12.0, 450.0, "cost"),
    ("g1", "g2", "N", 300.0, 75.0, "load"),
    ("v_up", "v_down", "m/s", 12.0, 4.0, "energy loss"),
    ("burn_a", "burn_b", "s", 60.0, 400.0, "total impulse loss"),
]

# (quantity, variable, unit, lower, upper, objective description) — >= stated, <= compiled.
FLIP_FAMILY = [
    ("margin", "m", "kg", 50.0, 12.0, "dry mass"),
    ("range", "rng", "km", 250.0, 900.0, "burn time"),
    ("thrust", "T", "kN", 1.8, 6.0, "burn duration"),
    ("altitude", "alt", "km", 185.0, 1200.0, "propellant"),
    ("power", "P", "kW", 0.4, 2.5, "radiator area"),
    ("delta-v", "dv", "km/s", 1.5, 4.2, "stages"),
    ("load", "F", "N", 600.0, 5000.0, "structural mass"),
    ("duty", "D", "", 0.2, 1.0, "heater mass"),
]

# (quantity, variable, reference unit, wrong unit, cap) — same values, wrong scale.
UNIT_FAMILY = [
    ("velocity", "v", "km/s", "m/s", 7.5),
    ("altitude", "h", "km", "m", 400.0),
    ("propellant", "m_p", "kg", "t", 120.0),
    ("altitude", "h", "", "m", 400.0),
    ("depth", "d", "", "cm", 55.0),
    ("burn time", "t_b", "h", "s", 2.5),
    ("thrust", "T", "N", "kN", 600.0),
    ("force", "F", "", "kN", 600.0),
    ("mass", "m", "t", "kg", 3.5),
    ("time", "t", "s", "min", 90.0),
    ("thrust", "F_t", "kN", "N", 4.0),
    ("depth", "z", "mm", "m", 2.5),
]

# (objective, expression, reference sense, wrong sense, x cap, y cap, unit) — only the objective lies.
OBJ_FAMILY = [
    ("cost", "x + y", "minimize", "maximize", 5.0, 5.0, ""),
    ("fuel", "x", "minimize", "maximize", 120.0, None, "kg"),
    ("cost", "x - y", "minimize", "minimize", 5.0, 5.0, ""),
    ("loss", "x + 2*y", "minimize", "maximize", 3.0, 2.0, ""),
    ("reward", "x + y", "maximize", "minimize", 4.0, 9.0, ""),
    ("cost", "2*x + y", "minimize", "maximize", 1.5, 6.0, ""),
    ("mass", "x + y", "minimize", "maximize", 10.0, 20.0, "t"),
    ("signal", "x + y", "maximize", "minimize", 30.0, 30.0, ""),
]

# (constraint, expression, rhs, unit, x cap, y cap, objective expression, extra prompt clause, unit)
DROP_FAMILY = [
    ("sum_cap", "x + y - 12", "<=", 0.0, "", 4.0, 9.0, "x + y", "and x plus y must stay at most 12", ""),
    ("sum_floor", "1 - x - y", "<=", 0.0, "", 4.0, 9.0, "x + y", "and x plus y must be at least 1", ""),
    ("mass_cap", "x", "<=", 10.0, "kg", 12.0, None, "x", "and propellant x at most 10 kg", "kg"),
    ("thrust_min", "x", ">=", 1.0, "kN", 2.0, None, "x", "and thrust x at least 1 kN", "kN"),
    ("ratio", "x - 3*y", "<=", 0.0, "", 9.0, 4.0, "x + y", "and x no more than 3 times y", ""),
    ("floor", "x", ">=", 2.0, "", 6.0, None, "x", "and x at least 2", ""),
    ("power_min", "x", ">=", 1.0, "kW", 2.5, None, "x", "and power x at least 1 kW", "kW"),
    ("band", "x - y - 3", "<=", 0.0, "", 5.0, 5.0, "x - y", "and x minus y at most 3", ""),
]


def synthetic_cases():
    out = []
    for k, (a, b, u, ua, ub, obj) in enumerate(SWAP_FAMILY):
        ref = _ir([_var(a, u, upper=ua), _var(b, u, upper=ub)], [_obj("cost", f"{a} + {b}", unit=u)])
        bad = _ir([_var(a, u, upper=ub), _var(b, u, upper=ua)], [_obj("cost", f"{a} + {b}", unit=u)])
        out.append({"id": f"syn-swap-{k}", "class": "variable_swap", "source": "synthetic",
                    "note": f"upper bounds of {a} and {b} swapped",
                    "prompt": f"minimize {obj} {a} + {b}; {a} must be at most {ua:g}{u} and "
                              f"{b} must be at most {ub:g}{u}; both are nonnegative",
                    "explanations": [], "reference_ir": ref, "compiled_ir": bad})
    for k, (desc, n, u, lo, hi, obj) in enumerate(FLIP_FAMILY):
        ref = _ir([_var(n, u, upper=hi)], [_obj("cost", n, unit=u)], [_con("lower_bound", n, ">=", lo, u)])
        bad = copy.deepcopy(ref)
        bad["constraints"][0]["sense"] = "<="
        out.append({"id": f"syn-flip-{k}", "class": "direction_flip", "source": "synthetic",
                    "note": f"constraint lower_bound on {n}: >= became <=",
                    "prompt": f"minimize {obj} {desc} {n}; {n} must be at least {lo:g}{u} and at most {hi:g}{u}",
                    "explanations": [], "reference_ir": ref, "compiled_ir": bad})
    for k, (desc, n, u_ref, u_bad, cap) in enumerate(UNIT_FAMILY):
        ref = _ir([_var(n, u_ref, upper=cap)], [_obj("cost", n, unit=u_ref)])
        bad = copy.deepcopy(ref)
        bad["variables"][0]["unit"] = u_bad
        bad["objectives"][0]["unit"] = u_bad
        stated = f"{cap:g}{u_ref}"
        out.append({"id": f"syn-unit-{k}", "class": "unit_error", "source": "synthetic",
                    "note": f"{n} unit {u_ref!r} -> {u_bad!r}, every value unchanged",
                    "prompt": f"minimize the {desc} {n}; {n} must not exceed {stated}",
                    "explanations": [], "reference_ir": ref, "compiled_ir": bad})
    for k, (name, expr, s_ref, s_bad, xc, yc, u) in enumerate(OBJ_FAMILY):
        variables = [_var("x", u, upper=xc)] + ([_var("y", u, upper=yc)] if yc is not None else [])
        ref = _ir(variables, [_obj(name, expr, s_ref, u)])
        bad = copy.deepcopy(ref)
        if s_bad != s_ref:
            bad["objectives"][0]["sense"] = s_bad
            note = f"objective {name} sense {s_ref} -> {s_bad}"
        else:
            bad["objectives"][0]["expression"] = "x + y" if expr != "x + y" else "x - y"
            note = f"objective {name} expression {expr} replaced by {bad['objectives'][0]['expression']}"
        caps = f"x must be at most {xc:g}{u}" + (f" and y at most {yc:g}{u}" if yc is not None else "")
        out.append({"id": f"syn-obj-{k}", "class": "objective_swap", "source": "synthetic", "note": note,
                    "prompt": f"minimize {name} {expr} where {caps}" if s_ref == "minimize"
                    else f"maximize {name} {expr} where {caps}",
                    "explanations": [], "reference_ir": ref, "compiled_ir": bad})
    for k, (name, expr, sense, rhs, u, xc, yc, obj_expr, clause, ou) in enumerate(DROP_FAMILY):
        variables = [_var("x", ou, upper=xc)] + ([_var("y", ou, upper=yc)] if yc is not None else [])
        constraint = {"name": name, "expression": expr, "sense": sense, "rhs": float(rhs), "unit": u}
        ref = _ir(variables, [_obj("cost", obj_expr, unit=ou)], [constraint])
        bad = copy.deepcopy(ref)
        bad["constraints"] = []
        prompt = (f"minimize {obj_expr} with {('x at most ' + format(xc, 'g') + ou)}"
                  + (f", y at most {yc:g}{ou}" if yc is not None else "") + f", {clause}")
        text = f"constraint {name}: {expr} {sense} {rhs:g}{(' ' + u) if u else ''} ({clause})"
        out.append({"id": f"syn-drop-{k}", "class": "constraint_to_explanation", "source": "synthetic",
                    "note": f"constraint {name} moved into the assumptions", "prompt": prompt,
                    "explanations": [text], "reference_ir": ref, "compiled_ir": bad})
    return out


# --------------------------------------------------------------------------- detection

def run_case(case):
    reference = parse_problem(case["reference_ir"])
    compiled = parse_problem(case["compiled_ir"])
    owner = split_prompt(case["prompt"]).owner
    gate = uncovered_statements(extract_statements(owner), compiled, case["explanations"], [])
    diffs = revision_diff(reference, compiled)
    report = semantically_equivalent(compiled, reference, tools=opaque_tools(compiled, reference),
                                     samples=PROBE_SAMPLES, seed=PROBE_SEED)
    layers = {"gate": bool(gate), "structural": bool(diffs), "probe": not report.equivalent}
    return {**{key: case[key] for key in ("id", "class", "source", "note")},
            "detected": any(layers.values()), "layers": layers,
            "gate_uncovered": [f"{s.direction} {s.value:g} ({s.text})" for s in gate],
            "structural_diffs": [d.kind for d in diffs],
            "probe_reasons": list(report.reasons)[:3]}


def false_rejects(cases):
    """Correct models must stay covered and self-equivalent: the false-rejection half of the contract."""
    gate_failures, probe_failures, n = [], [], 0
    for case in cases:
        ir = case.get("reference_ir")
        if not ir or case.get("expected_outcome") != "compile":
            continue
        n += 1
        problem = parse_problem(ir)
        uncovered = uncovered_statements(extract_statements(split_prompt(case["prompt"]).owner), problem,
                                         case_assumptions(case), [])
        if uncovered:
            gate_failures.append({"id": case["id"],
                                  "statements": [f"{s.direction} {s.value:g} ({s.text})" for s in uncovered]})
        report = semantically_equivalent(problem, problem, tools=opaque_tools(problem),
                                         samples=PROBE_SAMPLES, seed=PROBE_SEED)
        if not report.equivalent:
            probe_failures.append({"id": case["id"], "reasons": list(report.reasons)[:3]})
    return {"n_references": n, "gate_false_rejects": gate_failures, "probe_false_rejects": probe_failures}


def clopper_pearson(k, n, alpha=0.05):
    """Exact two-sided 95% CI for a binomial miss rate."""
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def run_all(cases=None):
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))["cases"]
    cases = cases if cases is not None else corpus_cases(corpus) + synthetic_cases()
    rows = [run_case(case) for case in cases]
    per_class = {}
    for cls in CLASSES:
        cls_rows = [row for row in rows if row["class"] == cls]
        misses = [row["id"] for row in cls_rows if not row["detected"]]
        per_class[cls] = {"n": len(cls_rows), "detected": len(cls_rows) - len(misses), "misses": misses,
                          "miss_rate": (len(misses) / len(cls_rows)) if cls_rows else None,
                          "ci95_miss_rate": clopper_pearson(len(misses), len(cls_rows)),
                          "by_layer": {layer: sum(bool(row["layers"][layer]) for row in cls_rows)
                                       for layer in ("gate", "structural", "probe")}}
    return {"protocol": "e14c-02 adversarial v1", "corpus": str(CORPUS.relative_to(ROOT)),
            "probe": {"samples": PROBE_SAMPLES, "seed": PROBE_SEED},
            "classes": per_class, "false_reject": false_rejects(corpus),
            "totals": {"cases": len(rows), "detected": sum(row["detected"] for row in rows),
                       "false_passes": [row["id"] for row in rows if not row["detected"]]},
            "cases": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", help="write the JSON report here")
    args = parser.parse_args(argv)
    report = run_all()
    print(f"{'class':30}{'n':>4}{'det':>5}{'miss':>6}  miss rate [95% CI]           gate/str/probe")
    for cls, c in report["classes"].items():
        lo, hi = c["ci95_miss_rate"]
        ci = "n/a" if lo is None else f"[{lo:.4f}, {hi:.4f}]"
        lay = c["by_layer"]
        print(f"{cls:30}{c['n']:>4}{c['detected']:>5}{len(c['misses']):>6}"
              f"  {c['miss_rate']:.3f} {ci:20}  {lay['gate']:>4}/{lay['structural']:>4}/{lay['probe']:>4}"
              + (f"  MISSES: {c['misses']}" if c["misses"] else ""))
    fr = report["false_reject"]
    print(f"false rejects: gate {len(fr['gate_false_rejects'])}/{fr['n_references']} references,"
          f" probe {len(fr['probe_false_rejects'])}/{fr['n_references']}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"report: {args.out}")
    ok = not report["totals"]["false_passes"] and not fr["gate_false_rejects"] and not fr["probe_false_rejects"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
