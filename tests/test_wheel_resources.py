"""A built wheel carries the schemas and data files the package loads.

CI installs the package in editable mode, where a file missing from ``[tool.setuptools.package-data]`` still loads.
"""
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

def _installed(name: str, minimum: tuple[int, ...] = ()) -> bool:
    """Read the version from metadata; importing setuptools can trip its distutils shim in a conda env."""
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    parts = tuple(int(p) for p in re.findall(r"\d+", version)[: len(minimum)])
    return parts >= minimum


pytestmark = pytest.mark.skipif(
    not (_installed("pip") and _installed("setuptools", (70, 1))),  # 70.1 is the first release that builds wheels without the wheel package
    reason="needs pip and setuptools >= 70.1",
)

REPO = Path(__file__).resolve().parents[1]

# An example config that docs run by its repository path; no code loads it.
NOT_SHIPPED = {"orbitopt/data/flightlab/mission_leo_two_stage.yaml"}

LOAD_RESOURCES = """
import json
import orbitopt
from orbitopt.scenes import scene_cache
from orbitopt.environment.space_weather import BUNDLED_CACHE_DIR, load_space_weather_cache
from orbitopt.evidence import replay, sealing
from orbitopt.flightlab.replay_context import _packaged_inputs
from orbitopt.hifi import report
from orbitopt.verify import acceptance_matrix, independent_dynamics

acceptance_matrix.load_matrix()
load_space_weather_cache(BUNDLED_CACHE_DIR)
replay.verifier_implementation_digest()
vehicles, targets = _packaged_inputs()
assert vehicles and targets
print(json.dumps([orbitopt.__file__, *map(str, [
    replay.schema_path(), sealing.schema_path(), report.schema_path(), acceptance_matrix.matrix_schema_path(),
    scene_cache.shipped_dir() / "manifest.json", independent_dynamics._VEHICLE_YAML])]))
"""


@pytest.fixture(scope="module")
def wheel(tmp_path_factory):
    # Build from a copy: setuptools writes build/ and *.egg-info beside the sources and reuses a stale build/.
    tmp = tmp_path_factory.mktemp("wheel")
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(REPO / name, tmp)
    shutil.copytree(REPO / "src" / "orbitopt", tmp / "src" / "orbitopt", ignore=shutil.ignore_patterns("__pycache__"))
    built = subprocess.run([sys.executable, "-m", "pip", "wheel", str(tmp), "--no-deps", "--no-build-isolation",
                            "--no-index", "--no-cache-dir", "--wheel-dir", str(tmp / "dist")],
                           capture_output=True, text=True, timeout=300)
    assert built.returncode == 0, built.stdout + built.stderr
    return next((tmp / "dist").glob("*.whl"))


def test_wheel_contains_every_schema_and_data_file(wheel):
    source = REPO / "src"
    expected = {path.relative_to(source).as_posix() for top in ("schemas", "data")
                for path in (source / "orbitopt" / top).rglob("*") if path.is_file() and not path.name.startswith(".")}
    missing = expected - NOT_SHIPPED - set(zipfile.ZipFile(wheel).namelist())
    assert not missing, f"add to [tool.setuptools.package-data] in pyproject.toml: {sorted(missing)}"


def test_resources_load_from_the_unpacked_wheel(wheel, tmp_path):
    zipfile.ZipFile(wheel).extractall(tmp_path)
    run = subprocess.run([sys.executable, "-c", LOAD_RESOURCES], cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(tmp_path)}, timeout=300)
    assert run.returncode == 0, run.stderr
    for path in map(Path, json.loads(run.stdout)):
        assert path.is_file() and path.is_relative_to(tmp_path), path
