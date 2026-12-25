#!/usr/bin/env python3
"""Fail if pyproject, CI, env specs or docs drift from support-matrix.json.

Stdlib only and Python 3.10-compatible, so it can run as the first CI step
before any environment is built. Usage: python scripts/check_support_matrix.py [--root DIR]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _read(root: Path, rel: str) -> str:
    return (root / rel).read_text(encoding="utf-8")


def _next_minor(version: str) -> str:
    major, minor = version.split(".")
    return f"{major}.{int(minor) + 1}"


def _requires_python(supported) -> str:
    return f">={supported[0]},<{_next_minor(supported[-1])}"


def _lockfile_platforms(text: str):
    # metadata.platforms is a `  - <platform>` list under `metadata:`.
    m = re.search(r"(?m)^metadata:\n(.*?)(?=^\S)", text, re.S)
    if not m:
        return None
    m = re.search(r"(?m)^  platforms:\n((?:^  - \S+\n?)+)", m.group(1))
    return {ln.strip()[2:] for ln in m.group(1).splitlines()} if m else None


def check(root: Path) -> list[str]:
    errors: list[str] = []
    try:
        matrix = json.loads(_read(root, "support-matrix.json"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"support-matrix.json: unreadable ({exc})"]

    versions = matrix.get("python", {}).get("versions", [])
    supported = [v["version"] for v in versions if v.get("status") == "supported"]
    experimental = [v["version"] for v in versions if v.get("status") == "experimental"]
    if not supported or supported != sorted(set(supported)):
        errors.append(f"support-matrix.json: supported Python versions must be unique and sorted, got {supported}")
    if set(supported) & set(experimental):
        errors.append("support-matrix.json: a Python version is both supported and experimental")
    if any(v.get("status") not in ("supported", "experimental") for v in versions):
        errors.append("support-matrix.json: Python status must be 'supported' or 'experimental'")

    platforms = {p["id"]: p for p in matrix.get("platforms", [])}
    stacks = {s["id"]: s for s in matrix.get("stacks", [])}
    for sid, stack in stacks.items():
        if set(stack.get("python", [])) - set(supported):
            errors.append(f"support-matrix.json: stack {sid} uses non-supported Python {sorted(set(stack.get('python', [])) - set(supported))}")
        if set(stack.get("platforms", [])) - set(platforms):
            errors.append(f"support-matrix.json: stack {sid} names unknown platforms")
        if set(stack.get("ci_platforms", [])) - set(stack.get("platforms", [])):
            errors.append(f"support-matrix.json: stack {sid} ci_platforms is not a subset of its platforms")
        if "ci_python" in stack and stack["ci_python"] not in stack.get("python", []):
            errors.append(f"support-matrix.json: stack {sid} ci_python {stack['ci_python']} not in its python list")
    for pid, plat in platforms.items():
        implied = {sid for sid, s in stacks.items() if pid in s.get("platforms", [])}
        if set(plat.get("stacks", [])) != implied:
            errors.append(f"support-matrix.json: platform {pid} stacks {plat.get('stacks')} != stacks listing it {sorted(implied)}")
    for v in versions:
        if v.get("status") == "experimental" and v.get("stacks"):
            errors.append(f"support-matrix.json: experimental Python {v['version']} must not claim stacks")

    # --- pyproject.toml -------------------------------------------------
    try:
        pyproject = _read(root, "pyproject.toml")
    except OSError as exc:
        errors.append(f"pyproject.toml: unreadable ({exc})")
        pyproject = ""
    m = re.search(r'(?m)^requires-python\s*=\s*"([^"]+)"', pyproject)
    if not m:
        errors.append("pyproject.toml: no requires-python found")
    elif supported and m.group(1) != _requires_python(supported):
        errors.append(f"pyproject.toml: requires-python {m.group(1)!r} != {_requires_python(supported)!r} derived from support-matrix.json")
    classifiers = set(re.findall(r'"Programming Language :: Python :: (3\.\d+)"', pyproject))
    if classifiers != set(supported):
        errors.append(f"pyproject.toml: Python classifiers {sorted(classifiers)} != supported {supported}")

    # --- conda specs and lockfiles --------------------------------------
    for flavor in ("cpu", "gpu"):
        sid = f"locked-{flavor}"
        try:
            spec = _read(root, f"envs/{flavor}.yml")
        except OSError:
            errors.append(f"envs/{flavor}.yml: unreadable")
            continue
        m = re.search(r"(?m)^\s*-\s*python=([0-9.]+)\s*$", spec)
        if not m or m.group(1) not in stacks.get(sid, {}).get("python", []):
            errors.append(f"envs/{flavor}.yml: python pin {m.group(1) if m else None!r} != stack {sid} python {stacks.get(sid, {}).get('python')}")
        try:
            locked = _lockfile_platforms(_read(root, f"envs/{flavor}.conda-lock.yml"))
        except OSError:
            errors.append(f"envs/{flavor}.conda-lock.yml: unreadable")
            continue
        if locked != set(stacks.get(sid, {}).get("platforms", [])):
            errors.append(f"envs/{flavor}.conda-lock.yml: metadata.platforms {sorted(locked or [])} != stack {sid} platforms {sorted(stacks.get(sid, {}).get('platforms', []))}")

    # --- CI workflows ----------------------------------------------------
    workflows = {}
    for rel in (".github/workflows/ci.yml", ".github/workflows/gpu.yml",
                ".github/workflows/pages.yml", ".github/workflows/translate.yml",
                ".github/workflows/macos-intel.yml"):
        try:
            workflows[rel] = _read(root, rel)
        except OSError:
            errors.append(f"{rel}: unreadable")
    ci = workflows.get(".github/workflows/ci.yml", "")
    for rel, text in workflows.items():
        for ver in re.findall(r"python-version:\s*[\"']?([0-9]+\.[0-9]+)", text):
            if ver not in supported:
                errors.append(f"{rel}: python-version {ver} is not a supported Python version")
        for ver in re.findall(r"(?m)^\s*python([0-9]+\.[0-9]+) -m venv", text):
            if ver not in supported:
                errors.append(f"{rel}: python{ver} -m venv is not a supported Python version")
        for ver in re.findall(r"(?m)^\s*create-args:.*python=([0-9.]+)", text):
            if ver not in supported:
                errors.append(f"{rel}: create-args python={ver} is not a supported Python version")
    if ci:
        locked_platforms = set().union(*(set(stacks[s].get("platforms", [])) for s in ("locked-cpu", "locked-gpu")))
        drift_platforms = set(re.findall(r"(?:^|\s)-p\s+(\S+)", ci))
        if drift_platforms != locked_platforms:
            errors.append(f".github/workflows/ci.yml: lockfile-drift -p platforms {sorted(drift_platforms)} != locked platforms {sorted(locked_platforms)}")
        if not re.search(r"(?m)^\s*runs-on:\s*macos-15$", ci):
            errors.append(".github/workflows/ci.yml: no osx-arm64 test job (runs-on: macos-15)")
        for stack_id, ver in (("flightlab-landing", stacks.get("flightlab-landing", {}).get("ci_python")),
                              ("ci-tooling", stacks.get("ci-tooling", {}).get("ci_python"))):
            if ver and f'python{ver} -m venv' not in ci and f'python-version: "{ver}"' not in ci:
                errors.append(f".github/workflows/ci.yml: stack {stack_id} ci_python {ver} is not used")
        if "support-matrix.json" not in ci or "scripts/check_support_matrix.py" not in ci:
            errors.append(".github/workflows/ci.yml: no support-matrix drift-check job")
    intel = workflows.get(".github/workflows/macos-intel.yml", "")
    if intel and not (re.search(r"(?m)^\s*runs-on:\s*macos-15-intel$", intel) and re.search(r"(?m)^\s*- cron:", intel)
                      and "pytest tests/" in intel):
        errors.append(".github/workflows/macos-intel.yml: osx-64 must run the full suite on a schedule (runs-on: macos-15-intel)")
    gpu = workflows.get(".github/workflows/gpu.yml", "")
    if gpu and ("runs-on: [self-hosted, linux, x64, gpu]" not in gpu or "envs/gpu.conda-lock.yml" not in gpu):
        errors.append(".github/workflows/gpu.yml: GPU job must run on a self-hosted linux/x64 GPU runner with envs/gpu.conda-lock.yml")

    # --- docs ------------------------------------------------------------
    def flat(text: str) -> str:
        return re.sub(r"\s+", " ", text)

    try:
        readme = _read(root, "README.md")
        badge = "%20%7C%20".join(supported)
        if f"python-{badge}" not in readme:
            errors.append(f"README.md: Python badge does not list {supported}")
    except OSError:
        errors.append("README.md: unreadable")

    try:
        quickstart = _read(root, "docs/quickstart.md")
        if supported:
            if f"Python {supported[0]}–{supported[-1]} is supported" not in flat(quickstart):
                errors.append(f"docs/quickstart.md: missing 'Python {supported[0]}–{supported[-1]} is supported'")
        if "support-matrix.json" not in quickstart:
            errors.append("docs/quickstart.md: does not point at support-matrix.json")
        for v in versions:
            row = next((ln for ln in quickstart.splitlines() if ln.startswith("|") and f"| {v['version']} |" in ln), None)
            if not row or v["status"] not in row:
                errors.append(f"docs/quickstart.md: Python table row for {v['version']} missing or status {v['status']!r} not shown")
        for plat in platforms.values():
            row = next((ln for ln in quickstart.splitlines() if ln.startswith("|") and f"| {plat['id']} |" in ln), None)
            if not row or plat["status"] not in row:
                errors.append(f"docs/quickstart.md: platform table row for {plat['id']} missing or status {plat['status']!r} not shown")
    except OSError:
        errors.append("docs/quickstart.md: unreadable")

    try:
        env_readme = _read(root, "envs/README.md")
        if "linux-64, win-64, osx-64, osx-arm64" not in env_readme:
            errors.append("envs/README.md: cpu lock platform list drifted")
        if "linux-64, win-64; no macOS" not in env_readme:
            errors.append("envs/README.md: gpu lock platform list drifted")
        if "`python=3.10`" not in env_readme or "support-matrix.json" not in env_readme:
            errors.append("envs/README.md: missing python=3.10 constraint or support-matrix.json pointer")
        if "python 3.11 or 3.12" not in flat(env_readme).lower():
            errors.append("envs/README.md: landing solver Python range drifted (expected 'python 3.11 or 3.12')")
    except OSError:
        errors.append("envs/README.md: unreadable")

    try:
        fl_ci = _read(root, "docs/flightlab-regression-ci.md")
        if "Python 3.12 with gfold" not in fl_ci or "locked TudatPy Python 3.10" not in fl_ci:
            errors.append("docs/flightlab-regression-ci.md: landing/cross-env Python versions drifted")
    except OSError:
        errors.append("docs/flightlab-regression-ci.md: unreadable")
    return errors


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args(argv)
    errors = check(args.root)
    for err in errors:
        print(f"support-matrix: {err}", file=sys.stderr)
    if errors:
        print(f"support-matrix: {len(errors)} drift error(s) -- edit support-matrix.json first, then fix the files named above", file=sys.stderr)
        return 1
    print("support-matrix: pyproject, CI, envs and docs agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
