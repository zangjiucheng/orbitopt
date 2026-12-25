"""R02-09: support-matrix.json is the single source of truth.

The check itself is the guard; these tests pin its observable behaviour:
it passes on this repository and fails when pyproject, CI, envs or docs
drift from the matrix (the failure mode the task exists to prevent).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_support_matrix.py"
# Everything the check reads (lockfiles are only read for metadata.platforms,
# so the real files can be copied whole).
FILES = [
    "support-matrix.json",
    "pyproject.toml",
    "README.md",
    ".github/workflows/ci.yml",
    ".github/workflows/gpu.yml",
    ".github/workflows/pages.yml",
    ".github/workflows/translate.yml",
    ".github/workflows/macos-intel.yml",
    "docs/quickstart.md",
    "docs/flightlab-regression-ci.md",
    "envs/README.md",
    "envs/cpu.yml",
    "envs/gpu.yml",
    "envs/cpu.conda-lock.yml",
    "envs/gpu.conda-lock.yml",
]


def _run(root: Path):
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root)],
                          capture_output=True, text=True)


def test_support_matrix_agrees_with_repo():
    result = _run(ROOT)
    assert result.returncode == 0, result.stderr


def _copy_tree(tmp_path: Path) -> Path:
    for rel in FILES:
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    return tmp_path


@pytest.mark.parametrize("rel,old,new,needle", [
    ("pyproject.toml", 'requires-python = ">=3.10,<3.13"', 'requires-python = ">=3.10,<3.14"', "requires-python"),
    ("pyproject.toml", '"Programming Language :: Python :: 3.12",', '"Programming Language :: Python :: 3.13",', "classifiers"),
    (".github/workflows/ci.yml", 'python-version: "3.12"', 'python-version: "3.13"', "python-version 3.13"),
    (".github/workflows/ci.yml", "runs-on: macos-15\n", "runs-on: ubuntu-latest\n", "osx-arm64"),
    (".github/workflows/macos-intel.yml", "    - cron:", "    # - cron:", "osx-64"),
    ("envs/cpu.yml", "  - python=3.10", "  - python=3.11", "envs/cpu.yml"),
    ("README.md", "3.10%20%7C%203.11%20%7C%203.12", "3.10%20%7C%203.11", "README.md"),
    ("docs/quickstart.md", "| 3.12 | supported |", "| 3.12 | experimental |", "docs/quickstart.md"),
])
def test_drift_in_any_surface_fails(tmp_path, rel, old, new, needle):
    root = _copy_tree(tmp_path)
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"fixture drifted: {old!r} not in {rel}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    result = _run(root)
    assert result.returncode == 1, result.stdout + result.stderr
    assert needle in result.stderr
