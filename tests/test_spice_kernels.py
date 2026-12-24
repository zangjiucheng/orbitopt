"""The standard SPICE kernels are loaded once per process, whatever asks for them."""
import re
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src" / "orbitopt"


def test_only_one_module_loads_the_standard_kernels():
    callers = {path.relative_to(SOURCE).as_posix() for path in SOURCE.rglob("*.py")
               if re.search(r"^\s*spice\.load_standard_kernels\(\)", path.read_text(encoding="utf-8"), re.M)}
    assert callers == {"spice_kernels.py"}


def test_checking_many_tours_loads_the_kernels_once(monkeypatch):
    spice = pytest.importorskip("tudatpy.interface").spice
    from orbitopt.evolve.problems.suite import TRAINING
    from orbitopt.solve.verify import compare_planets

    loads, load = [], spice.load_standard_kernels
    monkeypatch.setattr(spice, "_orbitopt_kernels_loaded", False, raising=False)
    monkeypatch.setattr(spice, "load_standard_kernels", lambda: (loads.append(1), load()))
    tour = TRAINING[0]
    x = [sum(tour.launch_window) / 2, *(sum(days) / 2 for days in tour.leg_days)]
    for _ in range(3):
        assert compare_planets(tour, x)["encounters"]
    assert len(loads) == 1
