"""No new import cycles between the top-level units of ``src/orbitopt`` (subpackages and top-level modules).

The two tables record the cycles that exist today. Shrink them when a cycle goes away; do not extend them to make
a new import pass. ``python scripts/import_graph.py`` prints the current graph.
"""
import runpy
from pathlib import Path

import pytest

GRAPH = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "import_graph.py"))

# Units that import each other, counting every import (function bodies and TYPE_CHECKING blocks too).
MUTUAL_IMPORTS = {
    ("agent", "llm_env"),
    ("cli", "crossenv"),
    ("crossenv", "rendezvous"),
    ("crossenv", "verify"),
    ("flightlab", "mission"),
    ("flightlab", "verify"),
    ("flightlab", "viz"),
    ("gnc", "rendezvous"),
    ("gnc", "verify"),
    # Older than the launch package: verify -> ground_track -> injection -> verify was a cycle of three units.
    ("launch", "verify"),
    ("mission", "verify"),
    ("optimization", "science"),
    ("optimization", "uncertainty"),
    # Older than the packages: the mission registry runs the pipeline, and the pipeline reads the scene format and cache.
    ("pipeline", "scenes"),
    ("rendezvous", "verify"),
    # verify <-> viz until the scene builders moved from viz to scenes: builders verify what they fly, and
    # verify.benchmarks flies the starship_ascent builder.
    ("scenes", "verify"),
    ("scenes", "viz"),
}

# importer -> imported units, for each import that runs at import time and lies on a cycle of such imports.
MODULE_LEVEL_CYCLE = {
    "astro": {"mission"},
    "attitude": {"flightlab", "mission"},
    "cislunar": {"astro", "mission"},
    "digital_twin": {"attitude", "environment", "flightlab", "mission", "subsystems"},
    "environment": {"flightlab"},
    "flightlab": {"scenes", "viz"},
    "gnc": {"flightlab", "mission", "rendezvous"},
    "mission": {"flightlab", "verify"},
    "od": {"flightlab", "mission"},
    "rendezvous": {"flightlab", "gnc", "mission", "verify"},
    # The scene builders, which were in viz. The scene format, cache and registry are not on a cycle.
    "scenes": {"verify", "viz"},
    "ssa": {"flightlab", "mission", "od"},
    "subsystems": {"environment"},
    "verify": {"flightlab", "gnc", "rendezvous"},
    "viz": {"astro", "attitude", "cislunar", "digital_twin", "environment", "mission", "od", "scenes", "ssa",
            "subsystems", "verify"},
}


def _where(found) -> str:
    places = dict.fromkeys(f"{imp.path.relative_to(GRAPH['PACKAGE'])}:{imp.line}" for imp in found)
    return ", ".join(list(places)[:3])


def test_no_new_pair_of_units_imports_each_other():
    edges = GRAPH["unit_edges"]()
    pairs = GRAPH["mutual_pairs"](edges)
    new = [f"{a} -> {b} ({_where(edges[a, b])}) and {b} -> {a} ({_where(edges[b, a])})"
           for a, b in sorted(pairs - MUTUAL_IMPORTS)]
    assert not new, "new import cycle, drop one direction:\n" + "\n".join(new)
    gone = sorted(MUTUAL_IMPORTS - pairs)
    assert not gone, f"no longer a cycle, delete from MUTUAL_IMPORTS: {gone}"


def test_module_level_cycles_do_not_grow():
    edges = GRAPH["module_level_edges"](GRAPH["unit_edges"]())
    new = [f"{a} -> {b} ({_where(edges[a, b])})"
           for component in GRAPH["cycles"](edges) for a, b in sorted(edges)
           if {a, b} <= component and b not in MODULE_LEVEL_CYCLE.get(a, ())]
    assert not new, "new module-level import on a cycle, remove it or invert the dependency:\n" + "\n".join(new)


@pytest.mark.parametrize("source, pairs, module_level_cycles", [
    ("from orbitopt.b import x", {("a", "b")}, [{"a", "b"}]),
    ("import orbitopt.b.sub", {("a", "b")}, [{"a", "b"}]),
    ("from orbitopt import b", {("a", "b")}, [{"a", "b"}]),
    ("from ..b import x", {("a", "b")}, [{"a", "b"}]),
    ("try:\n    from .. import b\nexcept ImportError:\n    b = None", {("a", "b")}, [{"a", "b"}]),
    ("def f():\n    from orbitopt.b import x", {("a", "b")}, []),
    ("if TYPE_CHECKING:\n    from orbitopt.b import x", {("a", "b")}, []),
    ("from orbitopt.c import x", set(), [{"a", "b", "c"}]),
    ("from .sibling import x\nimport json", set(), []),
])
def test_graph_sees_the_cycle_an_import_closes(tmp_path, source, pairs, module_level_cycles):
    # b imports a and c imports b, so an import of b or c inside a closes a cycle.
    package = tmp_path / "orbitopt"
    for name, text in {"__init__.py": "", "a/__init__.py": "", "a/mod.py": source,
                       "b/__init__.py": "from orbitopt.a import mod", "c.py": "from orbitopt import b"}.items():
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_text(text, encoding="utf-8")
    edges = GRAPH["unit_edges"](package)
    assert GRAPH["mutual_pairs"](edges) == pairs
    assert GRAPH["cycles"](GRAPH["module_level_edges"](edges)) == module_level_cycles
