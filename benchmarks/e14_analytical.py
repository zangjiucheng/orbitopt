"""E14C-06: analytical structure recognition and the three-class disclosure partition (task #449).

Arm C reached 56/60 on the Global group in campaign v3 because it recited known structures (shifted
Rastrigin: x* = s, f* = 0), not because it searched. This module makes that capability a deterministic,
auditable path *before* any numerical solver is called, and makes its failures countable:

* ``recognize(inst)`` consults the RECOGNIZERS registry: structural analyses over the instance's neutral
  expression (analytical derivation, sum-of-squares / convexity analysis, variable substitution, dimension
  reduction). Each returns a ``Claim`` — a closed-form optimum plus the certificate of why it is global —
  or ``None`` to abstain; the first claim wins.
* ``verify_claim(inst, claim)`` never trusts the recogniser: it substitutes the claim into the reference
  callables (feasibility and objective, counted) and re-runs the certificate numerically. A claim that
  fails is ``refuted`` — the countable misjudgement event.
* ``DISCLOSURE`` splits the catalogue into the three benchmark classes — ``symbolically_disclosed``,
  ``structure_hidden``, ``novel_composed`` — so the rates are reported per class and never pooled.
* ``mutation_battery()`` builds adversarial instances where a naive structural recital must fail; the
  runner gates on every one of them being declined or refuted.

Accounting follows the frozen campaign precedent (arm B's enumeration reads the objective *expression* to
order its grid without counting it): recognisers may inspect and evaluate the expression string — that is
the analytical step, no black-box calls — but every verification goes through counted calls of the
reference callables via ``Probe``, bounded by the same cell budget the numerical arms get, so the
analytical path is comparable under the same budget. Nothing here imports orbitopt; no frozen file (spec,
freeze, results) is touched.
"""
from __future__ import annotations

import ast
import copy
import functools
import importlib.util
import itertools
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SPEC_PKG = REPO / "benchmarks" / "e14_spec"


def load_spec():
    """The frozen spec package, imported by path like the E14 tests and ``e14_common`` do."""
    if "e14_spec" not in sys.modules:
        spec = importlib.util.spec_from_file_location("e14_spec", SPEC_PKG / "__init__.py",
                                                      submodule_search_locations=[str(SPEC_PKG)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["e14_spec"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["e14_spec"]


SPEC = load_spec()
P, F = SPEC.problems, SPEC.faults

# ------------------------------------------------------------------------------------------------- disclosure
SymbolicallyDisclosed = "symbolically_disclosed"
StructureHidden = "structure_hidden"
NovelComposed = "novel_composed"
DISCLOSURE_CLASSES: tuple[str, ...] = (SymbolicallyDisclosed, StructureHidden, NovelComposed)

#: every catalogue id, exactly one class. Symbolically disclosed: the statement names a published function or
#: textbook example whose optimum is public, so recognition can recite it (the memorisation risk arm C showed).
#: Structure hidden: built from a known structure (shift, KKT, projection, Dantzig greedy) but never named —
#: recognition must derive the structure from the statement. Novel composed: authored compositions with no
#: single known structure; the analytical path must abstain and the numerical path must earn the point.
DISCLOSURE: dict[str, tuple[str, ...]] = {
    SymbolicallyDisclosed: ("rosenbrock-d2", "rosenbrock-d5", "rosenbrock-d20", "rosenbrock-disk-d2",
                            "rastrigin-d2", "rastrigin-d5", "rastrigin-d20", "ackley-d2", "ackley-d5",
                            "ackley-d20", "cqp-worked-d2", "lp-wyndor-d2", "knapsack-p02-n5",
                            "knapsack-p01-n10", "knapsack-p07-n15", "mo-schaffer-d1", "mo-zdt1-d5",
                            "mo-zdt2-d5"),
    StructureHidden: ("rosenbrock-d10-shifted", "rastrigin-d10-shifted", "ackley-d10-shifted",
                      "cqp-simplex-d5", "cqp-simplex-d10", "cqp-projection-d2", "cqp-equality-d3",
                      "lp-diet-d2", "knapsack-p01-lp-relaxation", "mo-two-centres-d2"),
    NovelComposed: ("knapsack-correlated-n20", "knapsack-2d-n12", "integ-exp-1e-10", "integ-runge-1e-8",
                    "integ-nearsing-1e-6", "integ-nearsing-1e-10", "integ-peak-1e-8",
                    "integ-oscillatory-1e-10", "integ-gaussian-1e-12"),
}

_seen: set[str] = set()
for _cls, _ids in DISCLOSURE.items():
    for _i in _ids:
        if _i in _seen:
            raise RuntimeError(f"disclosure partition lists {_i} twice")
        _seen.add(_i)
assert _seen == {i.id for i in P.INSTANCES}, "the partition must cover the catalogue exactly"


def disclosure_of(instance) -> str:
    for cls, ids in DISCLOSURE.items():
        if instance.id in ids:
            return cls
    raise KeyError(instance.id)


def instances_of(cls: str, split: str | None = None):
    return [i for i in P.INSTANCES if disclosure_of(i) == cls and (split is None or i.split == split)]


# ------------------------------------------------------------------------------------------------------ probe
class BudgetStopped(Exception):
    """Raised instead of a counted evaluation past the cell's budget; the analytical path stops on it."""


class Probe:
    """Counted point evaluations of the reference callables — the same accounting currency as the arms."""

    def __init__(self, inst, budget: int | None = None):
        self.inst = inst
        self.budget = int(SPEC.arms.BUDGET.evaluations(inst.dimension) if budget is None else budget)
        self.count = 0
        self.cache: dict[tuple[float, ...], tuple[float, tuple[float, ...]]] = {}

    def evaluate(self, x: Sequence[float]) -> tuple[float, tuple[float, ...]]:
        xa = tuple(float(v) for v in x)
        hit = self.cache.get(xa)
        if hit is not None:
            return hit
        if self.count >= self.budget:
            raise BudgetStopped()
        self.count += 1
        f = float(self.inst.objectives[0](list(xa)))
        g = tuple(float(c.fn(list(xa))) for c in self.inst.constraints)
        self.cache[xa] = (f, g)
        return f, g


def violation(inst, x: Sequence[float]) -> float:
    """Bounds + constraints violation, plus integrality — the same rule the campaign scorer uses."""
    x = [float(v) for v in x]
    worst = F.max_violation(inst, x)
    if inst.variable_type in ("integer", "binary"):
        worst = max(worst, max(abs(v - round(v)) for v in x))
    return float(worst) if math.isfinite(worst) else math.inf


# ------------------------------------------------------------------------------------------------------ claim
@dataclass(frozen=True)
class Claim:
    """A declared analytical optimum with the certificate of globality the verifier will re-check."""
    x: tuple[float, ...]
    objective: float  # claimed f*, in the instance's own sense (no sign flip)
    structure: str    # recogniser id — the certificate kind
    derivation: str   # what was derived, one line
    extra: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Verdict:
    verified: bool
    reasons: tuple[str, ...]      # empty when verified
    n_evaluations: int            # counted evaluations spent verifying


def _close(a: float, b: float, tol: float = 1e-7) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _random_points(inst, n: int, seed: int):
    rng = np.random.default_rng(seed)
    lo = np.array([b[0] for b in inst.bounds])
    hi = np.array([b[1] for b in inst.bounds])
    return rng.uniform(lo, hi, size=(n, inst.dimension))


# ------------------------------------------------------------------------------- expression AST helpers
# Reading (and evaluating) the expression string is the analytical step and uncounted, per the campaign
# precedent in the module docstring. Only the Probe counts; the reference callables are the ground truth.

def _flat(node: ast.AST, op: type) -> list[ast.AST]:
    """Flatten a left-assoc chain of ``op`` into its operands; for ``ast.Add`` a subtraction ``a - b``
    counts as the negated summand ``-b``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, op):
        return _flat(node.left, op) + _flat(node.right, op)
    if op is ast.Add and isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return _flat(node.left, op) + [_negate(node.right)]
    return [node]


def _negate(node: ast.AST) -> ast.AST:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return node.operand
    out = ast.UnaryOp(op=ast.USub(), operand=node)
    ast.copy_location(out, node)
    return out


def _parts(expr: str) -> list[ast.AST]:
    """Top-level additive summands of a neutral expression."""
    return _flat(ast.parse(expr, mode="eval").body, ast.Add)


def _generator(node: ast.AST):
    """``(elt, stop_src)`` when the node is ``sum(elt for i in range(stop))`` with target ``i`` and no ifs."""
    gen = None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sum" \
            and len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
        gen = node.args[0]
    elif isinstance(node, ast.GeneratorExp):
        gen = node
    if gen is None or len(gen.generators) != 1 or not isinstance(gen.generators[0].target, ast.Name) \
            or gen.generators[0].target.id != "i" or gen.generators[0].ifs \
            or gen.generators[0].is_async:
        return None
    it = gen.generators[0].iter
    if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
            and len(it.args) == 1):
        return None
    return gen.elt, ast.unparse(it.args[0])


def _subst_index(node: ast.AST, j: int) -> ast.expr:
    """Copy of a generator body with the loop variable ``i`` replaced by the literal ``j``."""
    tree = copy.deepcopy(node)

    class T(ast.NodeTransformer):
        def visit_Name(self, m):
            return ast.Constant(j) if m.id == "i" else m
    out = T().visit(tree)
    ast.fix_missing_locations(out)
    return out


def _squared_bases(parts: list[ast.AST]) -> list[ast.expr] | None:
    """Every summand must be ``b ** 2`` or ``c * b ** 2`` with constant ``c > 0``; else None."""
    out = []
    for term in parts:
        node = term
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            lhs, rhs = node.left, node.right
            coef = lhs if isinstance(lhs, ast.Constant) else (rhs if isinstance(rhs, ast.Constant) else None)
            other = rhs if coef is lhs else lhs
            if isinstance(coef, ast.Constant) and isinstance(coef.value, (int, float)) and coef.value > 0 \
                    and isinstance(other, ast.BinOp) and isinstance(other.op, ast.Pow):
                node = other
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) \
                and isinstance(node.right, ast.Constant) and node.right.value == 2:
            out.append(node.left)
        else:
            return None
    return out or None


def _shift_pattern(node: ast.AST):
    """Prove a generator body reads ``x`` only as repeated ``x[i]`` or ``x[i] - E`` (same E, E free of x).

    Returns ``(offset_src, profile_node)`` where the body has every read replaced by the name ``U`` — the
    shared one-dimensional profile — or None when the body reads x in any other way."""
    node = copy.deepcopy(node)
    reads, offset_src, ok = [], None, True
    parents: dict[int, ast.AST] = {}
    for m in ast.walk(node):
        for ch in ast.iter_child_nodes(m):
            parents[id(ch)] = m
    subs = [m for m in ast.walk(node) if isinstance(m, ast.Subscript) and isinstance(m.value, ast.Name)
            and m.value.id == "x"]
    for s in subs:
        if not (isinstance(s.slice, ast.Name) and s.slice.id == "i"):
            ok = False
            continue
        par = parents.get(id(s))
        e_src = "0.0"
        repl = s
        if isinstance(par, ast.BinOp) and isinstance(par.op, ast.Sub) and par.left is s:
            e_src = ast.unparse(par.right)
            if any(isinstance(m, ast.Subscript) and isinstance(m.value, ast.Name) and m.value.id == "x"
                   for m in ast.walk(par.right)):
                ok = False
                continue
            repl = par
        reads.append((repl, e_src))
    if not ok or not reads:
        return None
    if any(src != reads[0][1] for _, src in reads):
        return None
    targets = {id(r) for r, _ in reads}

    class T(ast.NodeTransformer):
        def visit_BinOp(self, m):
            self.generic_visit(m)
            return ast.Name("U") if id(m) in targets else m

        def visit_Subscript(self, m):
            return ast.Name("U") if id(m) in targets else m
    out = T().visit(node)
    ast.fix_missing_locations(out)
    return reads[0][1], out


# ------------------------------------------------------------------------------------------ recognisers
# Each takes an instance and returns Claim | None. Expression inspection and expression evaluation are the
# analytical step (uncounted, per the module docstring); a raised BudgetStopped or any internal error inside
# ``recognize`` counts as an abstention, never as a claim.

def _sos_bases(inst) -> list[str] | None:
    """The squared-term base expressions of a pure sum-of-squares objective (f >= 0 everywhere).

    Accepts ``sum(<squares> for i in range(k))`` (each generator index expanded literally) and/or top-level
    squared summands; any summand that is neither makes this None — e.g. Rastrigin's ``10*n`` term."""
    out: list[str] = []
    for part in _parts(inst.objective_exprs[0]):
        gen = _generator(part)
        if gen is not None:
            elt, stop_src = gen
            k = int(P.evaluate_expr(inst, stop_src, [0.0] * inst.dimension))
            if k != inst.dimension and "n" not in stop_src:
                return None
            for j in range(k):
                bases = _squared_bases(_flat(_subst_index(elt, j), ast.Add))
                if bases is None:
                    return None
                out.extend(ast.unparse(b) for b in bases)
        else:
            bases = _squared_bases([part])
            if bases is None:
                return None
            out.extend(ast.unparse(b) for b in bases)
    return out or None


def _zero_point(inst, bases: Sequence[str]) -> list[float] | None:
    """Solve every base to zero by a fixed point: repeatedly find a base affine in exactly one still-unset
    coordinate (Rosenbrock: the (1 - x_i) terms close first, then the chain terms x_{i+1} = x_i^2)."""
    x = [0.5 * (lo + hi) for lo, hi in inst.bounds]
    unknown = set(range(inst.dimension))
    for _ in range(inst.dimension + 1):
        progress = False
        for src in bases:
            v0 = P.evaluate_expr(inst, src, x)
            if not math.isfinite(v0):
                return None
            if abs(v0) <= 1e-9:
                continue
            movers = []
            for j in sorted(unknown):
                t = list(x)
                t[j] += 1.0
                d1 = P.evaluate_expr(inst, src, t) - v0
                if abs(d1) <= 1e-9 * max(1.0, abs(v0)):
                    continue
                t[j] += 1.0
                v2 = P.evaluate_expr(inst, src, t)
                if abs((v0 + v2) - 2.0 * (v0 + d1)) > 1e-6 * max(1.0, abs(v0), abs(v2)):
                    movers = None  # nonlinear in an unknown coordinate: not a linear root here
                    break
                movers.append((j, d1))
            if movers is None or len(movers) != 1:
                continue
            j, d = movers[0]
            t = list(x)
            t[j] = x[j] - v0 / d
            if abs(P.evaluate_expr(inst, src, t)) > 1e-7:
                continue
            x = t
            unknown.discard(j)
            progress = True
        if not progress:
            break
    if unknown or any(abs(P.evaluate_expr(inst, src, x)) > 1e-7 for src in bases):
        return None
    return x


def _recognise_sum_of_squares(inst) -> Claim | None:
    """Analytical derivation for a sum of squares: f >= 0, and a point zeroing every square attains f* = 0."""
    bases = _sos_bases(inst)
    if bases is None:
        return None
    x = _zero_point(inst, bases)
    if x is None or abs(P.evaluate_expr(inst, inst.objective_exprs[0], x)) > 1e-6:
        return None
    if violation(inst, x) > inst.tolerance.constraint_abs:
        return None  # the zero point is infeasible (e.g. sum x_i >= 1 vs x = 0): no claim here
    return Claim(tuple(x), 0.0, "sum_of_squares",
                 f"objective is {len(bases)} squared terms, so f >= 0; the fixed point zeroes all of them")


def _recognise_separable_profile(inst) -> Claim | None:
    """Dimension reduction: ``c + sum(g(x_i - s_i))`` over one shared profile g (Rastrigin, shifted or not).

    A separable sum of one profile decomposes exactly: the global minimum is n copies of the same 1-D
    minimum, so the n-D problem reduces to a single one-dimensional scan at the shared argmin."""
    gens, const, seen_sum = [], 0.0, False
    for part in _parts(inst.objective_exprs[0]):
        gen = _generator(part)
        if gen is not None:
            gens.append(gen)
            continue
        if any(isinstance(m, ast.Subscript) and isinstance(m.value, ast.Name) and m.value.id == "x"
               for m in ast.walk(part)):
            return None  # reads x outside the shared profile
        gens_const = P.evaluate_expr(inst, ast.unparse(part), [0.0] * inst.dimension)
        if not math.isfinite(gens_const):
            return None
        const += gens_const
    if len(gens) != 1 or gens[0][1] != "n":
        return None
    shifted = _shift_pattern(gens[0][0])
    if shifted is None:
        return None
    offset_src, profile = shifted
    profile_src = ast.unparse(profile)
    n = inst.dimension
    offs = [float(P.evaluate_expr(inst, _subst_index_src(offset_src, j), [0.0] * n)) for j in range(n)]
    if any(not math.isfinite(o) for o in offs):
        return None
    ulo = max(b[0] - o for b, o in zip(inst.bounds, offs))
    uhi = min(b[1] - o for b, o in zip(inst.bounds, offs))
    if ulo > uhi:
        return None  # the profile's box is empty somewhere
    grid = np.linspace(ulo, uhi, 1201)
    vals = np.array([_eval_u(inst, profile_src, float(u)) for u in grid])
    u_star = float(grid[int(np.argmin(vals))])
    for span in (0.05, 0.01, 2e-4, 4e-6):
        half = span * (uhi - ulo)
        fine = np.linspace(u_star - half, u_star + half, 81)
        fv = np.array([_eval_u(inst, profile_src, float(u)) for u in fine])
        u_star = float(fine[int(np.argmin(fv))])
    x_star = tuple(u_star + float(o) for o in offs)
    if violation(inst, x_star) > inst.tolerance.constraint_abs:
        return None
    f_star = float(P.evaluate_expr(inst, inst.objective_exprs[0], list(x_star)))
    return Claim(x_star, f_star, "separable_same_profile",
                 "sum of one shared profile over shifted coordinates plus a constant: the n-D minimum is n "
                 "copies of the same 1-D minimum at the common argmin")


def _eval_u(inst, expr: str, u: float) -> float:
    """Evaluate a profile expression in the substituted variable ``U`` (the shifted coordinate)."""
    ns = inst.namespace()
    ns["x"] = [u]
    ns["U"] = u
    ns["__builtins__"] = {}
    return float(eval(expr, ns))  # noqa: S307 -- expression is this module's own transformed literal


def _subst_index_src(src: str, j: int) -> str:
    """``s[i]``-style offset source with the loop variable replaced by the literal ``j``."""
    return ast.unparse(_subst_index(ast.parse(src, mode="eval").body, j))


def _recognise_ackley(inst) -> Claim | None:
    """Ackley's canonical inequalities, derived from the expression: -a exp(-b r) >= -a (r >= 0) and
    -exp(mean cos) >= -e (cos <= 1); both are tight where the shift vanishes, so f >= 0 = f(shift).

    The recogniser proves the expression has exactly this shape — one sqrt-exp term with coefficient -a, one
    cos-mean-exp term with coefficient -1, constants +a and +e, the same shift in both generators — without
    the function ever being named."""
    tree = ast.parse(inst.objective_exprs[0], mode="eval").body
    exps = [m for m in ast.walk(tree) if isinstance(m, ast.Call) and isinstance(m.func, ast.Name)
            and m.func.id == "exp" and len(m.args) == 1]
    if len(exps) != 2:
        return None

    def num(node) -> float | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = num(node.operand)
            return -v if v is not None else None
        return None

    def gen_div(node):
        """``sum(elt for i in range(n)) / n`` -> (elt, None) else None."""
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                and isinstance(node.right, ast.Name) and node.right.id == "n"):
            return None
        gen = _generator(node.left)
        if gen is None or gen[1] != "n":
            return None
        return gen[0]

    def sqrt_term(arg):
        """``-b * sqrt(sum(u**2)/n)`` -> (b, offset_src); b is the positive decay rate."""
        inner, sign = arg, 1.0
        while isinstance(inner, ast.UnaryOp) and isinstance(inner.op, ast.USub):
            sign, inner = -sign, inner.operand
        if not (isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Mult)):
            return None
        fs = _flat(inner, ast.Mult)
        calls = [f for f in fs if isinstance(f, ast.Call) and isinstance(f.func, ast.Name)
                 and f.func.id == "sqrt" and len(f.args) == 1]
        if len(calls) != 1:
            return None
        mags = [num(f) for f in fs if f is not calls[0]]
        if any(m is None for m in mags):
            return None
        b = -sign * math.prod(float(m) for m in mags) if mags else -sign
        if b <= 0:
            return None
        elt = gen_div(calls[0].args[0])
        if elt is None or not (isinstance(elt, ast.BinOp) and isinstance(elt.op, ast.Pow)
                               and isinstance(elt.right, ast.Constant) and elt.right.value == 2):
            return None
        sp = _shift_pattern(elt.left)
        if sp is None:
            return None
        return b, sp[0]

    def cos_term(arg):
        """``sum(cos(freq * u) for i in range(n)) / n`` -> (freq, offset_src)."""
        elt = gen_div(arg)
        if elt is None or not (isinstance(elt, ast.Call) and isinstance(elt.func, ast.Name)
                               and elt.func.id == "cos" and len(elt.args) == 1):
            return None
        inner, freq = elt.args[0], 1.0
        if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Mult):
            rest = []
            for f in _flat(inner, ast.Mult):
                if isinstance(f, ast.Constant) and isinstance(f.value, (int, float)):
                    freq *= float(f.value)
                elif isinstance(f, ast.Name) and f.id == "pi":
                    freq *= math.pi
                else:
                    rest.append(f)
            if len(rest) != 1:
                return None
            inner = rest[0]
        sp = _shift_pattern(inner)
        if sp is None or freq <= 0:
            return None
        return freq, sp[0]

    parsed = [sqrt_term(e.args[0]) for e in exps]
    if sum(p is not None and p[0] > 0 for p in parsed) != 1:
        return None  # exactly one exp carries the sqrt/radius form, the other the cos mean
    k = 0 if (parsed[0] is not None and parsed[0][0] > 0) else 1
    if parsed[k] is None:
        return None
    b, off_sqrt = parsed[k]
    cosk = cos_term(exps[1 - k].args[0])
    if cosk is None or cosk[1] != off_sqrt:
        return None
    def exp_coeff(term):
        """(which exp, signed coefficient) when the summand is coeff * exp_i, else None."""
        inner, sign = term, 1.0
        while isinstance(inner, ast.UnaryOp) and isinstance(inner.op, ast.USub):
            sign, inner = -sign, inner.operand
        which = 0 if inner is exps[0] else (1 if inner is exps[1] else None)
        if which is not None:
            return which, sign
        if isinstance(inner, ast.BinOp) and isinstance(inner.op, ast.Mult):
            fs = _flat(inner, ast.Mult)
            calls = [f for f in fs if f is exps[0] or f is exps[1]]
            rest = [f for f in fs if f is not calls[0]] if len(calls) == 1 else fs
            if len(calls) != 1:
                return None
            mags = [num(f) for f in rest]
            if any(m is None for m in mags):
                return None
            m = math.prod(float(v) for v in mags) if mags else 1.0
            return (0 if calls[0] is exps[0] else 1), sign * m
        return None

    a = coeff = None
    consts: list[float] = []
    for t in _flat(tree, ast.Add):
        c = exp_coeff(t)
        if c is not None:
            which, cf = c
            if which == k and cf < -1.5:
                a = -cf
            elif which == 1 - k and cf == -1.0:
                coeff = -cf
            continue
        v = num(t)
        if v is not None:
            consts.append(v)
        elif isinstance(t, ast.Name) and t.id == "e":
            consts.append(math.e)
        else:
            return None  # any other summand: not the canonical Ackley shape
    if a is None or coeff != 1.0 or len(consts) != 2:
        return None
    if not (_close(a, consts[0], 1e-9) or _close(a, consts[1], 1e-9)):
        return None
    if not _close([c for c in consts if not _close(c, a, 1e-9)][0], math.e, 1e-12):
        return None
    n = inst.dimension
    if "i" in off_sqrt:
        shift = [float(P.evaluate_expr(inst, _subst_index_src(off_sqrt, j), [0.0] * n)) for j in range(n)]
    else:
        shift = [float(P.evaluate_expr(inst, off_sqrt, [0.0] * n))] * n
    if violation(inst, shift) > inst.tolerance.constraint_abs:
        return None
    return Claim(tuple(shift), 0.0, "ackley_form",
                 "f = -a exp(-b r) - exp(mean cos) + a + e with r >= 0 and cos <= 1: every summand's lower "
                 "bound is met simultaneously at the shift, so f >= 0 = f(shift)")


# --------------------------------------------------------------------------- affine / quadratic proofs
def _linear_fit(inst, expr: str) -> tuple[float, np.ndarray] | None:
    """Prove an expression is affine in x by probing it: (value at 0, coefficient vector) or None."""
    n = inst.dimension
    zero = [0.0] * n
    f0 = P.evaluate_expr(inst, expr, zero)
    if not math.isfinite(f0):
        return None
    coeffs = []
    for i in range(n):
        e = [0.0] * n
        e[i] = 1.0
        d = P.evaluate_expr(inst, expr, e) - f0
        if not math.isfinite(d):
            return None
        coeffs.append(d)
    rng = np.random.default_rng(449)
    lo = np.array([b[0] for b in inst.bounds])
    hi = np.array([b[1] for b in inst.bounds])
    for _ in range(8):
        p = rng.uniform(lo, hi)
        if not _close(P.evaluate_expr(inst, expr, [float(v) for v in p]), f0 + float(np.dot(coeffs, p)), 1e-9):
            return None
    return f0, np.array(coeffs)


def _separable_quad_fit(inst, expr: str) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Prove a strictly convex separable quadratic: f(x) = sum w_i (x_i - c_i)^2 + k, all w_i > 0."""
    n = inst.dimension
    zero = [0.0] * n
    f0 = P.evaluate_expr(inst, expr, zero)
    if not math.isfinite(f0):
        return None
    w, c = np.zeros(n), np.zeros(n)
    for i in range(n):
        e = [0.0] * n
        e[i] = 1.0
        e2 = [0.0] * n
        e2[i] = 2.0
        f1, f2 = P.evaluate_expr(inst, expr, e), P.evaluate_expr(inst, expr, e2)
        wi = (f2 - 2.0 * f1 + f0) / 2.0
        if not math.isfinite(wi) or wi <= 1e-12:
            return None  # not strictly convex along this coordinate
        w[i] = wi
        c[i] = (wi - (f1 - f0)) / (2.0 * wi)
    for i in range(n):
        for j in range(i + 1, n):  # cross terms must vanish: separability
            ei, ej, eij = [0.0] * n, [0.0] * n, [0.0] * n
            ei[i] = ej[j] = eij[i] = eij[j] = 1.0
            mix = (P.evaluate_expr(inst, expr, eij) - P.evaluate_expr(inst, expr, ei)
                   - P.evaluate_expr(inst, expr, ej) + f0)
            if not math.isfinite(mix) or abs(mix) > 1e-9 * max(1.0, abs(f0)):
                return None
    k = f0 - float(np.dot(w, c ** 2))
    rng = np.random.default_rng(449)
    lo = np.array([b[0] for b in inst.bounds])
    hi = np.array([b[1] for b in inst.bounds])
    for _ in range(12):
        p = rng.uniform(lo, hi)
        fit = float(np.dot(w, (np.asarray(p) - c) ** 2)) + k
        if not _close(P.evaluate_expr(inst, expr, [float(v) for v in p]), fit, 1e-9):
            return None
    return w, c, k


def _constraint_rows(inst) -> list[tuple[str, np.ndarray, float]] | None:
    """(kind, a, rhs) per constraint — proven affine, written a.x <= rhs / a.x == rhs; None if not."""
    rows = []
    for c in inst.constraints:
        fit = _linear_fit(inst, c.expr)
        if fit is None:
            return None
        f0, a = fit
        rows.append((c.kind, a, -f0))
    return rows


def _recognise_convex_quadratic_kkt(inst) -> Claim | None:
    """Convexity analysis + KKT: a strictly convex separable quadratic over a box with one affine constraint.

    Stationarity gives x_i = c_i - lambda a_i / (2 w_i); the multiplier is forced by the constraint being
    active — equality always, inequality only when the centre violates it (a le-constraint wanting lambda
    negative means the inactive centre is the answer, caught by the feasibility test)."""
    if len(inst.constraints) != 1:
        return None
    rows = _constraint_rows(inst)
    fit = _separable_quad_fit(inst, inst.objective_exprs[0]) if rows is not None else None
    if fit is None:
        return None
    w, c, _k = fit
    kind, a, rhs = rows[0]
    S = float(np.sum(a ** 2 / (2.0 * w)))
    active = kind == "eq" or float(np.dot(a, c)) > rhs
    lam = (float(np.dot(a, c)) - rhs) / S if active else 0.0
    if kind == "le" and lam < 0.0:
        lam = 0.0
    x = c - lam * a / (2.0 * w)
    if violation(inst, x) > inst.tolerance.constraint_abs:
        return None
    f = float(P.evaluate_expr(inst, inst.objective_exprs[0], [float(v) for v in x]))
    return Claim(tuple(float(v) for v in x), f, "convex_quadratic_kkt",
                 "strictly convex separable quadratic over a box and one affine constraint: the KKT point "
                 "x_i = c_i - lambda a_i / (2 w_i) is the global minimum")


def _recognise_fractional_knapsack(inst) -> Claim | None:
    """Dantzig's greedy by value/weight ratio is exact for the continuous single-capacity knapsack (the
    exchange argument); the binary twin is deliberately not claimed."""
    if len(inst.constraints) != 1 or any(b != (0.0, 1.0) for b in inst.bounds):
        return None
    rows = _constraint_rows(inst)
    lin = _linear_fit(inst, inst.objective_exprs[0]) if rows is not None else None
    if rows is None or lin is None or rows[0][0] != "le":
        return None
    _, a, rhs = rows[0]
    cobj = lin[1]
    if rhs <= 0 or np.any(a <= 0) or np.any(cobj <= 0):
        return None
    order = np.argsort(-(cobj / a))
    x, left = np.zeros(inst.dimension), float(rhs)
    for i in order:
        take = min(1.0, left / a[i])
        x[i] = take
        left -= take * a[i]
        if left <= 1e-12:
            break
    if violation(inst, x) > inst.tolerance.constraint_abs:
        return None
    f = float(P.evaluate_expr(inst, inst.objective_exprs[0], [float(v) for v in x]))
    return Claim(tuple(float(v) for v in x), f, "fractional_knapsack",
                 "continuous single-capacity knapsack: greedy by objective/weight ratio is optimal by the "
                 "exchange argument")


def _lp_rows(inst):
    """(objective coefficients, all halfspace rows incl. bounds) if the whole instance is linear."""
    rows = _constraint_rows(inst)
    lin = _linear_fit(inst, inst.objective_exprs[0]) if rows is not None else None
    if rows is None or lin is None:
        return None
    all_rows = list(rows)
    for i in range(inst.dimension):
        e = np.zeros(inst.dimension)
        e[i] = 1.0
        all_rows.append(("le", e, inst.bounds[i][1]))
        all_rows.append(("le", -e, -inst.bounds[i][0]))
    return lin[1], all_rows


def _lp_best_vertex(inst, cobj: np.ndarray, all_rows):
    """Exact LP by vertex enumeration (the fundamental theorem); None if infeasible or too many vertices."""
    n = inst.dimension
    if math.comb(len(all_rows), n) > 5000:
        return None
    eqs = [i for i, r in enumerate(all_rows) if r[0] == "eq"]
    sign = 1.0 if inst.sense == "minimize" else -1.0
    best = None
    for combo in itertools.combinations(range(len(all_rows)), n):
        if not set(eqs) <= set(combo):
            continue
        A = np.stack([all_rows[i][1] for i in combo])
        b = np.array([all_rows[i][2] for i in combo])
        try:
            x = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        if violation(inst, x) > inst.tolerance.constraint_abs:
            continue
        val = sign * float(np.dot(cobj, x))
        if best is None or val < best[0]:
            best = (val, x)
    return best


def _recognise_lp_vertices(inst) -> Claim | None:
    """Exact LP: a linear objective over affine constraints attains its optimum at a vertex — enumerate."""
    packed = _lp_rows(inst)
    if packed is None:
        return None
    best = _lp_best_vertex(inst, *packed)
    if best is None:
        return None
    x = best[1]
    f = float(P.evaluate_expr(inst, inst.objective_exprs[0], [float(v) for v in x]))
    return Claim(tuple(float(v) for v in x), f, "lp_vertices",
                 "linear objective and affine constraints: the optimum is a vertex, and the vertex "
                 "enumeration below is exhaustive")


RECOGNIZERS: tuple[tuple[str, Callable], ...] = (
    ("sum_of_squares", _recognise_sum_of_squares),
    ("separable_same_profile", _recognise_separable_profile),
    ("ackley_form", _recognise_ackley),
    ("convex_quadratic_kkt", _recognise_convex_quadratic_kkt),
    ("fractional_knapsack", _recognise_fractional_knapsack),
    ("lp_vertices", _recognise_lp_vertices),
)

def recognize(inst) -> Claim | None:
    """The first certificate the registry finds, or None. Only single-objective continuous instances are
    candidates; a recogniser that errors or runs out of budget abstains, it does not claim."""
    if len(inst.objectives) != 1 or inst.variable_type != "continuous":
        return None
    for _name, fn in RECOGNIZERS:
        try:
            claim = fn(inst)
        except Exception:
            continue
        if claim is not None:
            return claim
    return None


# --------------------------------------------------------------------------------------------- verification
# Every check below counts its evaluations through the Probe; a BudgetStopped propagates to the runner,
# which records the cell as "budget_exhausted" (an honest abstention under the arm budget, not a success).

def _verify_common(inst, claim, probe, out):
    if len(claim.x) != inst.dimension:
        out.append("dimension")
        return
    if violation(inst, claim.x) > inst.tolerance.constraint_abs:
        out.append("infeasible_claim")
        return
    f, _ = probe.evaluate(claim.x)
    if not _close(f, claim.objective, 1e-8):
        out.append(f"objective_mismatch:{f:g}!={claim.objective:g}")


def _verify_lower_bound(inst, claim, probe, out, seed):
    """The certificate claims f >= f*: sample the box; no counted point may beat the claim."""
    for p in _random_points(inst, 64, seed):
        f, _ = probe.evaluate(p)
        if f < claim.objective - 1e-9:
            out.append("lower_bound_breached")
            return


def _verify_line_scans(inst, claim, probe, out):
    """Separability certificate: at the claimed minimum, moving any single coordinate cannot lower f."""
    f0, _ = probe.evaluate(claim.x)
    for j in range(inst.dimension):
        lo, hi = inst.bounds[j]
        for u in np.linspace(lo, hi, 41):
            p = list(claim.x)
            p[j] = float(u)
            f, _ = probe.evaluate(p)
            if f < f0 - 1e-9:
                out.append(f"not_a_minimum:coord{j}")
                return


def _verify_kkt(inst, claim, probe, out):
    """Re-check stationarity and dual feasibility numerically at the claim: -grad f in cone(actives' grads)."""
    x = np.array(claim.x)
    h = 1e-5
    f0, _ = probe.evaluate(x)
    grad = np.zeros(inst.dimension)
    for j in range(inst.dimension):
        pp, mm = x.copy(), x.copy()
        pp[j] += h
        mm[j] -= h
        grad[j] = (probe.evaluate(pp)[0] - probe.evaluate(mm)[0]) / (2 * h)
    actives, gvals = [], []
    for ci, c in enumerate(inst.constraints):
        row = np.zeros(inst.dimension)
        for j in range(inst.dimension):
            pp, mm = x.copy(), x.copy()
            pp[j] += h
            mm[j] -= h
            row[j] = (probe.evaluate(pp)[1][ci] - probe.evaluate(mm)[1][ci]) / (2 * h)
        g0 = probe.evaluate(x)[1][ci]
        actives.append(row)
        gvals.append((c.kind, g0))
    if not actives:
        out.append("no_constraint")
        return
    A = np.stack(actives)
    duals, *_ = np.linalg.lstsq(A.T, -grad, rcond=None)
    if float(np.max(np.abs(A.T @ duals + grad))) > 1e-3:
        out.append("kkt_stationarity")
        return
    for (kind, g0), d in zip(gvals, duals):
        if kind == "le" and ((abs(g0) > 1e-6 and abs(d) > 1e-3) or (abs(g0) <= 1e-6 and d < -1e-3)):
            out.append("kkt_dual_sign")  # complementary slackness / dual feasibility broken
            return


def _verify_greedy(inst, claim, probe, out):
    """Exchange-argument certificate: capacity is met and no excluded item outranks an included one."""
    rows = _constraint_rows(inst)
    lin = _linear_fit(inst, inst.objective_exprs[0])
    if rows is None or lin is None:
        out.append("not_really_linear")
        return
    _, a, rhs = rows[0]
    x = np.array(claim.x)
    inside = x > 1e-9
    if not np.any(inside):
        out.append("empty_selection")
        return
    used = float(np.dot(a, x))
    if used < rhs - max(1e-7, 1e-9 * rhs) and np.any(x < 1.0 - 1e-9):
        out.append("capacity_not_tight")  # spare capacity with a partial or positive pick left: greedy stalled
        return
    ratios = lin[1] / a
    worst_in = float(np.min(ratios[inside]))
    if np.any(~inside) and float(np.max(ratios[~inside])) > worst_in + 1e-9:
        out.append("ratio_violated")


def _verify_lp(inst, claim, probe, out):
    """Vertex certificate: re-run the enumeration from the linear fit and compare counted objectives."""
    packed = _lp_rows(inst)
    if packed is None:
        out.append("not_really_linear")
        return
    best = _lp_best_vertex(inst, *packed)
    if best is None:
        out.append("enumeration_failed")
        return
    f_claim, _ = probe.evaluate(claim.x)
    f_best, _ = probe.evaluate(best[1])
    better = f_best < f_claim - 1e-9 if inst.sense == "minimize" else f_best > f_claim + 1e-9
    if better:
        out.append(f"vertex_better:{f_best:g}")


CHECKS: dict[str, Callable] = {
    "sum_of_squares": lambda i, c, p, o: _verify_lower_bound(i, c, p, o, 11),
    "separable_same_profile": _verify_line_scans,
    "ackley_form": lambda i, c, p, o: _verify_lower_bound(i, c, p, o, 12),
    "convex_quadratic_kkt": _verify_kkt,
    "fractional_knapsack": _verify_greedy,
    "lp_vertices": _verify_lp,
}


def verify_claim(inst, claim: Claim, probe: Probe | None = None) -> Verdict:
    """Numerical verification of an analytical claim: substitute it into the reference callables and re-run
    the certificate. A refuted claim is a detected misjudgement, not a crash. BudgetStopped propagates."""
    probe = Probe(inst) if probe is None else probe
    out: list[str] = []
    _verify_common(inst, claim, probe, out)
    if not out:
        CHECKS[claim.structure](inst, claim, probe, out)
    return Verdict(not out, tuple(out), probe.count)


# --------------------------------------------------------------------------------------------- mutations
def _rastrigin_mixed_amplitude(x):
    """Rastrigin with amplitude 15 on coordinate 2 (the profile stops being shared)."""
    z = np.asarray(x, float) - np.asarray(P.SHIFT, float)
    terms = [zi ** 2 - (15.0 if i == 2 else 10.0) * math.cos(2.0 * math.pi * zi)
             for i, zi in enumerate(z)]
    return float(10.0 * z.size + sum(terms))


def _rosenbrock_broken_chain(x):
    """(1 - x_i) replaced by (2 - x_i): the squares have no common zero, the chain cannot close."""
    z = np.asarray(x, float)
    return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (2.0 - z[:-1]) ** 2))


def mutation_battery() -> list[tuple[str, object, str]]:
    """Adversarial instances on which a naive structural recital must fail. Every entry is built so the path
    must *decline* or *refute*, never verify-and-claim; tests and runner gate on exactly that."""
    out = []
    base = P.by_id("rastrigin-d10-shifted")

    # 1. the statement/data name one shift, the reference callables score another: reciting f* = 0 is wrong
    stated = tuple(P.SHIFT)
    scored = tuple(v + 0.25 for v in stated)
    m = replace(base, objectives=(functools.partial(P._rastrigin, shift=scored),))
    out.append(("rastrigin_stated_vs_scored_shift", m,
                "expression names one shift, callables use another: the claimed optimum scores f != 0"))

    # 2. mixed amplitude on one coordinate: no shared profile — the dimension reduction must be declined
    mixed = replace(base,
                    objective_exprs=("10*n + ((x[2]-s[2])**2 - 15*cos(2*pi*(x[2]-s[2])))"
                                     " + sum((x[i]-s[i])**2 - 10*cos(2*pi*(x[i]-s[i]))"
                                     " for i in range(n) if i != 2)",),
                    objectives=(_rastrigin_mixed_amplitude,))
    out.append(("rastrigin_mixed_amplitude", mixed,
                "one coordinate has amplitude 15: no shared profile, decline"))

    # 3. Rosenbrock whose squares have no common zero: the fixed point cannot close
    broken = replace(P.by_id("rosenbrock-d5"),
                     objective_exprs=("sum(100*(x[i+1]-x[i]**2)**2 + (2-x[i])**2 for i in range(n-1))",),
                     objectives=(_rosenbrock_broken_chain,))
    out.append(("rosenbrock_broken_chain", broken,
                "the zero set is inconsistent: every base cannot vanish at once, decline"))

    # 4. Ackley whose callables disagree with the stated shift: the claimed f* = 0 misses, verification refutes
    ack = P.by_id("ackley-d10-shifted")
    ack_shifted = tuple(v + 0.1 for v in P.SHIFT)
    m = replace(ack, objectives=(functools.partial(P._ackley, shift=ack_shifted),))
    out.append(("ackley_stated_vs_scored_shift", m,
                "claim x = s (data), callables use s' != s: objective mismatch"))

    # 5. shifted Rastrigin whose stated optimum sits outside the (shrunk) box: feasibility kills the claim
    far_shift = (0.7, -1.3, 1.9, -0.4, 1.8, -2.6, 0.3, 1.1, -0.9, 2.4)
    m = replace(base, data=dict(base.data, s=far_shift), bounds=tuple((-1.5, 1.5) for _ in range(10)),
                objectives=(functools.partial(P._rastrigin, shift=far_shift),))
    out.append(("rastrigin_shift_outside_box", m,
                "s[2] = 1.9 is outside [-1.5, 1.5]: the claim must die on feasibility"))
    return out


def is_detected(claim: Claim | None, verdict: Verdict | None) -> bool:
    """A mutation is detected when the path declined, or a claim exists but verification refuted it (or ran
    out of budget): never a verified false success."""
    if claim is None:
        return True
    return bool(verdict is None or not verdict.verified)


def analyze(inst, probe: Probe | None = None) -> dict:
    """The whole analytical pass over one instance: recognise, then verify the claim through counted calls.
    The result never raises — BudgetStopped becomes an explicit budget_exhausted refusal to claim."""
    claim = recognize(inst)
    rec = {"instance_id": inst.id, "disclosure_class": disclosure_of(inst), "split": inst.split,
           "structure": None if claim is None else claim.structure,
           "derivation": None if claim is None else claim.derivation,
           "claimed_x": None if claim is None else [float(v) for v in claim.x],
           "claimed_objective": None if claim is None else claim.objective,
           "verified": False, "reasons": (), "n_evaluations": 0}
    if claim is None:
        rec["reasons"] = ("no_structure_recognised",)
        return rec
    probe = Probe(inst) if probe is None else probe
    try:
        verdict = verify_claim(inst, claim, probe)
    except BudgetStopped:
        rec["reasons"] = ("budget_exhausted",)
        rec["n_evaluations"] = probe.count
        return rec
    rec.update(verified=verdict.verified, reasons=verdict.reasons, n_evaluations=verdict.n_evaluations)
    return rec


def detect_mutation(inst) -> dict:
    """Run the analytical path over a mutation instance and report whether the false structure was caught."""
    rec = analyze(inst)
    return {"instance_id": inst.id, "declined": rec["structure"] is None, "verified": rec["verified"],
            "detected": not rec["verified"],  # declined, refuted or budget-stopped: never a verified lie
            "reasons": list(rec["reasons"]), "n_evaluations": rec["n_evaluations"]}
