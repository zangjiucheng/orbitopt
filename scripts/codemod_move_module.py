#!/usr/bin/env python3
"""Move ``orbitopt`` modules and rewrite every caller, with no compatibility stubs.

    python scripts/codemod_move_module.py launch_sites=launch.launch_sites injection=launch.injection
    python scripts/codemod_move_module.py --check launch_sites=launch.launch_sites

Names are dotted paths below ``orbitopt``. The script runs ``git mv`` for each module that is still at its old
path, then rewrites imports (absolute, ``from package import module``, relative) and every ``orbitopt.<old>`` or
``orbitopt/<old>.py`` in code, strings, comments and docstrings. Rerunning it changes nothing, so it can also
migrate callers that arrive later in a merge. ``--check`` writes nothing and exits 1 if there is work left.

``orbitopt.<old>.<name>`` is rewritten only when ``<name>`` exists in the module, because the repository also uses
such strings as format ids (``orbitopt.execution.record``). Ids in the packaged schemas are always kept, and
``--keep`` protects an id that equals a module path, except in an import statement. Kept strings and mentions in skipped
trees (docs, translations, JSON, recorded data) are listed at the end. The target package needs an ``__init__.py``; the
script does not write one.

A module may move into a package of its own name (``pipeline=pipeline.pipeline``). ``orbitopt.pipeline`` alone then
still means the old module, so name the new package ``orbitopt/pipeline/`` in prose.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
PACKAGE = SRC / "orbitopt"
ROOTS = ("src/", "tests/", "benchmarks/", "scripts/", "examples/", ".github/workflows/", "pyproject.toml")
# src/orbitopt/__init__.py is in the E14 code digest (CODE_GLOBS in benchmarks/e14_common.py): even a docstring edit
# would move it.
SKIPPED = ("benchmarks/results/", "tests/data/", "examples/runs/", "src/orbitopt/__init__.py",
           "scripts/codemod_move_module.py")
SUFFIXES = {".py", ".toml", ".yml", ".yaml", ".md", ".sh"}


def source_file(module: str) -> Path:
    """The file of ``orbitopt.<module>``, or the directory when it is a package."""
    path = PACKAGE.joinpath(*module.split("."))
    file = path.with_name(path.name + ".py")
    return path if path.is_dir() and not file.exists() else file


def defined_names(path: Path) -> set[str]:
    """Names reachable as ``module.name``: top-level definitions, imports and assignments, or submodules."""
    names: set[str] = set()
    if path.is_dir():
        names |= {p.stem for p in path.iterdir()}
        path = path / "__init__.py"
    pending: list[ast.AST] = [ast.parse(path.read_text(encoding="utf-8"))]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            continue  # its body binds locals, not module names
        pending.extend(ast.iter_child_nodes(node))
        if isinstance(node, ast.alias):
            names.add(node.asname or node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def schema_ids() -> set[str]:
    """Every ``orbitopt.*`` constant in the packaged schemas."""
    def strings(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("const", "enum"):
                    yield from (v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str))
                else:
                    yield from strings(value)
        elif isinstance(node, list):
            for value in node:
                yield from strings(value)

    return {s for path in PACKAGE.rglob("*.json") if "schemas" in path.parts
            for s in strings(json.loads(path.read_text(encoding="utf-8"))) if s.startswith("orbitopt.")}


class Codemod:
    def __init__(self, moves: dict[str, str], keep: set[str]):
        self.moves = {f"orbitopt.{old}": f"orbitopt.{new}" for old, new in moves.items()}
        self.names = {}
        self.arrived: dict[str, set[str]] = {}
        """Modules below ``old`` that are new paths, when a move goes into a package named like the module."""
        for old, new in moves.items():
            path = source_file(old)
            self.names[f"orbitopt.{old}"] = defined_names(path if is_pending(old, new) else source_file(new))
            self.arrived[f"orbitopt.{old}"] = set() if not new.startswith(old + ".") else (
                {n.split(".")[-1] for n in moves.values() if n.rpartition(".")[0] == old}
                | {p.stem for p in PACKAGE.joinpath(*old.split(".")).glob("*") if not p.name.startswith("__")})
        self.keep = keep | schema_ids()
        olds = "|".join(re.escape(old) for old in sorted(self.moves, key=len, reverse=True))
        self.dotted = re.compile(rf"(?<![\w.])({olds})(?![\w-])((?:\.\w+)*)")
        paths = "|".join(re.escape(old.replace(".", "/")) + (r"(?=\.py\b)" if self.arrived[old] else r"(?=\.py\b|/)")
                         for old in sorted(self.moves, key=len, reverse=True))
        self.slashed = re.compile(rf"(?<!\w)({paths})")
        # `from package import module` in a docstring or a code string, where rewrite_imports cannot see it.
        by_name = "|".join(rf"from {re.escape(package)} import {name}"
                           for package, _, name in (old.rpartition(".") for old in self.moves))
        self.by_name = re.compile(rf"\b({by_name})\b(?!\s*,)")
        self.kept: list[str] = []

    def moved(self, module: str) -> str | None:
        """The new path of ``module`` when it, or a package above it, moves."""
        for old, new in self.moves.items():
            below = module.removeprefix(old + ".")
            if module == old or below != module and below.split(".")[0] not in self.arrived[old]:
                return new + module[len(old):]
        return None

    def rewrite_text(self, text: str, where: str) -> str:
        def dotted(match: re.Match) -> str:
            old, rest = match.groups()
            before = text[text.rfind("\n", 0, match.start()) + 1:match.start()]
            imported = re.match(r"\s+import\s+\(?\s*(\w+)", text[match.end():])
            below = rest.split(".")[1] if rest else imported.group(1) if imported else None
            if below in self.arrived[old]:
                return match.group()
            in_import = re.search(r"(^\s*import\s[\w\s.,]*|\b(from|import)\s+)$", before)
            if match.group() in self.keep and not in_import or rest and below not in self.names[old]:
                self.kept.append(f"{where}: {match.group()}")
                return match.group()
            return self.moves[old] + rest

        def by_name(match: re.Match) -> str:
            _, package, _, name = match.group().split()
            target, _, new_name = self.moves[f"{package}.{name}"].rpartition(".")
            return f"from {target} import {new_name}" + (f" as {name}" if new_name != name else "")

        text = self.by_name.sub(by_name, self.dotted.sub(dotted, text))
        return self.slashed.sub(lambda m: self.moves[m.group(1).replace("/", ".")].replace(".", "/"), text)

    def rewrite_imports(self, text: str, package: tuple[str, ...], file_moves: bool) -> str:
        """Rewrite the ``from ... import`` statements that the text pass cannot: relative ones, and modules
        imported by name from their package. ``package`` holds the file before the move."""
        lines = text.encode("utf-8").splitlines(keepends=True)
        for node in reversed([n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.ImportFrom)]):
            base = package[:len(package) - node.level + 1] if node.level else ()
            module = ".".join((*base, *([node.module] if node.module else [])))
            if module.split(".")[0] != "orbitopt":
                continue
            groups: dict[str, list[str]] = {}
            if any(alias.name in self.arrived.get(module, ()) for alias in node.names):
                continue
            changed = bool(node.level) and (file_moves or self.moved(module) is not None)
            for alias in node.names:
                source, name = self.moved(module) or module, alias.name
                target = self.moves.get(f"{module}.{alias.name}")
                if target:
                    source, _, name = target.rpartition(".")
                    changed = True
                bound = alias.asname or alias.name
                groups.setdefault(source, []).append(name if name == bound else f"{name} as {bound}")
            if not changed:
                continue
            first, last = node.lineno - 1, (node.end_lineno or node.lineno) - 1
            indent = b" " * node.col_offset
            statements = [f"from {source} import {', '.join(names)}" for source, names in groups.items()]
            statements = [s if node.col_offset + len(s) <= 120 else
                          re.sub(r"import (.*)", r"import (\n    \1,\n)", s) for s in statements]
            new = "\n".join(statements).encode("utf-8").replace(b"\n", b"\n" + indent)
            lines[first:last + 1] = [lines[first][:node.col_offset] + new + lines[last][node.end_col_offset:]]
        return b"".join(lines).decode("utf-8")


def is_pending(old: str, new: str) -> bool:
    """Whether ``old`` still has to move: its path exists and is not just the package that ``new`` lives in."""
    path = source_file(old)
    return path.exists() and not (path.is_dir() and new.startswith(old + "."))


def tracked_files() -> list[str]:
    listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                            cwd=REPO, check=True, capture_output=True, text=True).stdout
    return sorted({f for f in listed.split("\0") if f and (REPO / f).is_file()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("moves", nargs="+", metavar="old=new", help="dotted paths below orbitopt")
    parser.add_argument("--keep", action="append", default=[], metavar="ID", help="never rewrite this exact string")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 if a file would change")
    args = parser.parse_args(argv)

    moves = dict(move.split("=", 1) for move in args.moves)
    codemod = Codemod(moves, set(args.keep))
    pending = {old: new for old, new in moves.items() if is_pending(old, new)}

    changed, leftovers = [], []
    for name in tracked_files():
        path = REPO / name
        if not name.startswith(ROOTS) or name.startswith(SKIPPED) or path.suffix not in SUFFIXES:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if name != SKIPPED[-1] and (codemod.dotted.search(text) or codemod.slashed.search(text)):
                leftovers.append(name)
            continue
        text = path.read_text(encoding="utf-8")
        new = codemod.rewrite_text(text, name)
        if path.suffix == ".py":
            in_src = path.is_relative_to(SRC)
            package = path.relative_to(SRC).parts[:-1] if in_src else ()
            module = ".".join(path.relative_to(SRC).with_suffix("").parts) if in_src else ""
            new = codemod.rewrite_imports(new, package, codemod.moved(module) is not None)
        if new != text:
            changed.append(name)
            if not args.check:
                path.write_text(new, encoding="utf-8")

    for old, new in pending.items():
        print(f"move {old} -> {new}")
        if not args.check:
            subprocess.run(["git", "mv", source_file(old), PACKAGE.joinpath(*new.split(".")).with_suffix(
                source_file(old).suffix)], cwd=REPO, check=True)
    for title, entries in (("rewritten", changed), ("kept, not a name in the module", codemod.kept),
                           ("skipped files that still name an old path", leftovers)):
        print(f"{len(entries)} {title}")
        for entry in entries:
            print(f"  {entry}")
    return int(args.check and bool(changed or pending))


if __name__ == "__main__":
    sys.exit(main())
