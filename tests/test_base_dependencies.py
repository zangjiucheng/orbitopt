"""Modules that must import with only the base dependencies in pyproject.toml (jsonschema, pyyaml), or less.

Each case runs in a new interpreter where every other third-party distribution is missing.
"""
import subprocess
import sys

import pytest

BLOCK = """
import sys

class Missing:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in {blocked!r}:
            raise ModuleNotFoundError("blocked: " + name, name=name)

sys.meta_path.insert(0, Missing())
"""
COMPUTE = {"numpy", "scipy", "pykep", "pygmo", "tudatpy", "numba", "jax", "cupy", "matplotlib", "pyvista", "PySide6"}
BASE = {"jsonschema", "yaml"}
VALIDATE_CONFIG = """
from orbitopt.pipeline import mission_config
from orbitopt.scenes.missions import BUILTIN_MISSION_CONFIGS
for config in BUILTIN_MISSION_CONFIGS.values():
    mission_config.validate_mission_config(config)
"""


@pytest.mark.parametrize("blocked, code", [
    (COMPUTE, "import orbitopt.scenes.scene_format"),
    (COMPUTE, "import orbitopt.scenes.missions; orbitopt.scenes.missions.list_missions()"),
    (COMPUTE, "import orbitopt.pipeline.mission_config"),
    (COMPUTE, VALIDATE_CONFIG),
    (COMPUTE | BASE, "import orbitopt.numerics, orbitopt.scenes.builders"),
    (COMPUTE | BASE, "import orbitopt.runtime.execution, orbitopt.runtime.execution_remote"),
    (COMPUTE | BASE, "import orbitopt.runtime._compute_worker"),
])
def test_imports_without(blocked, code):
    run = subprocess.run([sys.executable, "-c", BLOCK.format(blocked=blocked) + code],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr


def test_the_block_works():
    run = subprocess.run([sys.executable, "-c", BLOCK.format(blocked=COMPUTE) + "import numpy"],
                         capture_output=True, text=True, timeout=60)
    assert "blocked: numpy" in run.stderr
