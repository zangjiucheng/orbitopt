#!/usr/bin/env python3
"""Unit-level import graph of ``src/orbitopt``, read from the AST (nothing is imported).

A unit is a top-level subpackage or a top-level module. ``python scripts/import_graph.py`` prints the units that
import each other, the module-level cycles, and how many underscore names tests, benchmarks, scripts and examples
import from the package. ``tests/test_import_graph.py`` holds the committed limits.

Not seen: modules named in strings (``importlib.import_module``, the lazy ``__getattr__`` export tables).
"""
from __future__ import annotations

import ast
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "orbitopt"
CALLER_DIRS = ("tests", "benchmarks", "scripts", "examples")


@dataclass(frozen=True)
class Import:
    """One imported name. ``module`` is absolute; ``name`` is None for ``import module``."""

    path: Path
    line: int
    module: str
    name: str | None
    module_level: bool
    """Runs when the file is imported: outside every function body and every ``if TYPE_CHECKING:``."""


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"
            or isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def imports(path: Path, package: tuple[str, ...] = ()) -> Iterator[Import]:
    """Every import in ``path``. ``package`` is the dotted package holding the file, to resolve relative imports."""
    def visit(node: ast.AST, module_level: bool) -> Iterator[Import]:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield Import(path, node.lineno, alias.name, None, module_level)
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else ()
            module = ".".join((*base, *([node.module] if node.module else [])))
            for alias in node.names:
                yield Import(path, node.lineno, module, alias.name, module_level)
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            for child in node.body:
                yield from visit(child, False)
            for child in node.orelse:
                yield from visit(child, module_level)
        else:
            inner = module_level and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for child in ast.iter_child_nodes(node):
                yield from visit(child, inner)

    yield from visit(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)), True)


def unit_edges(package: Path = PACKAGE) -> dict[tuple[str, str], list[Import]]:
    """``{(importing unit, imported unit): imports}``, without imports inside one unit."""
    units = {p.stem for p in package.glob("*.py")} | {p.name for p in package.iterdir() if any(p.glob("*.py"))}
    edges: dict[tuple[str, str], list[Import]] = defaultdict(list)
    for path in sorted(package.rglob("*.py")):
        parts = path.relative_to(package).with_suffix("").parts
        for imp in imports(path, (package.name, *parts[:-1])):
            root, *rest = imp.module.split(".")
            if root != package.name:
                continue
            target = rest[0] if rest else imp.name if imp.name in units else "__init__"
            if target != parts[0]:
                edges[parts[0], target].append(imp)
    return dict(edges)


def module_level_edges(edges: dict[tuple[str, str], list[Import]]) -> dict[tuple[str, str], list[Import]]:
    kept = {edge: [imp for imp in found if imp.module_level] for edge, found in edges.items()}
    return {edge: found for edge, found in kept.items() if found}


def mutual_pairs(edges) -> set[tuple[str, str]]:
    return {(a, b) for a, b in edges if a < b and (b, a) in edges}


def cycles(edges) -> list[set[str]]:
    """The strongly connected components with more than one unit, largest first."""
    reach = {a: {b for x, b in edges if x == a} for a, _ in edges}
    for via in reach:  # Warshall's transitive closure
        for targets in reach.values():
            if via in targets:
                targets |= reach[via]
    components = {frozenset(b for b in targets if a in reach.get(b, ())) for a, targets in reach.items() if a in targets}
    return sorted(map(set, components), key=lambda c: (-len(c), sorted(c)))


def private_imports(repo: Path = REPO) -> list[Import]:
    """``from orbitopt[.x] import _name`` in the caller directories, one entry per name (dunders excluded)."""
    return [imp for top in CALLER_DIRS for path in sorted((repo / top).rglob("*.py")) for imp in imports(path)
            if imp.module.split(".")[0] == "orbitopt" and imp.name and imp.name.startswith("_")
            and not imp.name.startswith("__")]


def main() -> int:
    edges = unit_edges()
    pairs = sorted(mutual_pairs(edges))
    print(f"{len(pairs)} unit pairs import each other")
    for a, b in pairs:
        print(f"  {a} <-> {b}")
    for title, graph in (("all imports", edges), ("module-level imports", module_level_edges(edges))):
        print(f"cycles, {title}")
        for component in cycles(graph):
            print(f"  {len(component)}: {', '.join(sorted(component))}")
    private = private_imports()
    print(f"{len(private)} private names imported from orbitopt "
          f"({len({(i.path, i.line) for i in private})} statements, {len({i.path for i in private})} files)")
    for top in CALLER_DIRS:
        print(f"  {top}: {sum(i.path.is_relative_to(REPO / top) for i in private)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
