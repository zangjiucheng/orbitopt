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

## First tour in the app

Run `orbitopt` and choose **Help › Tutorials › First Tour to Mars…**. You can also press
**Cmd/Ctrl+K**, type `tutorial` and press Enter. With no saved work, the tutorial
button appears below **New** on the Research page.

1. Leave **Launch from** at Earth. Click **Remove flybys** and set **Go to** to Mars.
   The preview should show two planets. Click **Check route**.
2. Set **Launch between** to **2028-10-01** and **2029-03-01**. Select **Quick, 8 searches**
   under **Effort**. Keep the default limits and click **Check settings**.
3. Click **Solve** to start the local search. It uses no language model.
   **Go on** resumes a partial search. **Show the answer** opens a saved result.
4. Select **Tasks** and open the Earth to Mars row. On **Route**, look for the
   launch date, total delta-v and both independent checks. **Open in 3D** plays the route.

[![The first tour tutorial beside the Earth to Mars form with Quick selected](assets/research-tutorial.png)](assets/research-tutorial.png)

Our example launched on 2028-11-25 and arrived on 2029-09-23, with a total
delta-v of about 4,046 m/s. All eight searches agreed within 1% of the best result.
That agreement does not prove optimality. The rocket and launch site still need
their own [launch assessment](project.md#2-choose-a-launch).

## Answer a first question

To run the same example from a terminal, search for a low-cost route in that launch season.

```bash
orbitopt solve tour --planets earth,mars \
  --launch-from 2028-10-01 --launch-to 2029-03-01 --effort quick -o runs/first
orbitopt view runs/first/scene.json
```

The first command takes less than a minute. It prints the launch date, the burns and
the checks, and it uses no language model. The second command opens the route in 3D.

The desktop app can open the result from **Research › Missions** when you start
it in the same directory.

## Where to go next

- [A project from start to finish](project.md) takes this question all the way: rocket,
  ascent, reliability and arrival.
- [In-app tutorials](guide.md#in-app-tutorials) under **Help › Tutorials** walk through
  the 3D view, Launch → Ascent → Arrival, Optimize, Chat & Connections, Environment and
  Multi-body workspaces.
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
