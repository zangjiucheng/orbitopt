---
title: Quickstart
nav_order: 2
description: Install orbitopt and answer a first question.
---

# Quickstart

## Installation

You need git and [micromamba](https://mamba.readthedocs.io/). These commands create
the locked environment with all solvers and the desktop app:

```bash
git clone https://github.com/zangjiucheng/orbitopt.git
cd orbitopt
micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
micromamba activate orbitopt
pip install -e . --no-deps
```

Choose another installation if one of these fits you better:

| You want | Do this |
|---|---|
| CUDA on Linux or Windows | Use `envs/gpu.conda-lock.yml`. |
| Windows | Run `.\scripts\setup_env.ps1`, with `-Gpu` for CUDA. |
| Only to open scene files | `pip install -e '.[viewer]'` in a checkout. It has no solvers for orbits. |
| [Problems in plain language](agent/index.md) without the full environment | `pip install -e '.[agent]'` in a checkout. |

Python 3.10–3.12 is supported; the locked compute environment uses Python 3.10.
[Environment details](../envs/README.md) lists the optional parts.

## Answer a first question

Ask for the cheapest route from Earth to Mars in one launch season:

```bash
orbitopt solve tour --planets earth,mars \
  --launch-from 2028-10-01 --launch-to 2029-03-01 --effort quick -o runs/first
orbitopt view runs/first/scene.json
```

The first command takes less than a minute. It prints the launch date, the burns and
the checks, and it uses no language model. The second command opens the route in 3D.

To do the same in the app, run `orbitopt` and click **New › Solve a tour**.

## Where to go next

- [A project from start to finish](project.md) takes this question all the way: rocket,
  ascent, reliability and arrival.
- [Using Mission Control](guide.md) explains the app.
- [Other ways to run a mission](mission-configs.md) covers Earth orbits and YAML configs.
- `orbitopt --help` and `orbitopt <command> --help` list every option.

## Python and platform support

`support-matrix.json` at the repository root is the single source of truth.
`scripts/check_support_matrix.py` (run by CI) fails if `pyproject.toml`, the
CI workflows, `envs/` or this table drift from it. Change the matrix first,
then update the files the check names.

| Python | Status | CI |
|---|---|---|
| 3.10 | supported | Locked conda envs, full test suite |
| 3.11 | supported | No dedicated CI job (pip/viewer; gfold wheels are >=3.11) |
| 3.12 | supported | Landing, cross-env, pages, translate, lockfile-drift |
| 3.13 | experimental | No CI; excluded by `requires-python` — no pykep/tudatpy pairing for the full stack |

| Platform | Status | Locked envs | CI |
|---|---|---|---|
| linux-64 | supported | CPU and GPU | Full suite, Gate B, GPU (self-hosted) |
| osx-arm64 | supported | CPU only (no CUDA on macOS) | Full suite |
| osx-64 | supported | CPU only (no CUDA on macOS) | Full suite |
| win-64 | experimental | CPU and GPU | No CI job; lockfiles only — verify locally with `scripts/setup_env.ps1` |

The pip-installable package (`pip install -e .`, `[viewer]`, `[solvers]`)
accepts Python 3.10–3.12. The full compute stack is only available as the
locked conda environments, which pin Python 3.10.
