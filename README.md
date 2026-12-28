<p align="center">
  <img src="docs/assets/orbitopt-icon.png" alt="orbitopt icon: a tilted orbit with a spacecraft leaving a gap in it, around a central body" width="112" height="112">
</p>

<h1 align="center">orbitopt</h1>

<div align="center">

[![CI](https://github.com/zangjiucheng/orbitopt/actions/workflows/ci.yml/badge.svg)](https://github.com/zangjiucheng/orbitopt/actions/workflows/ci.yml)
[![Pages](https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml/badge.svg)](https://github.com/zangjiucheng/orbitopt/actions/workflows/pages.yml)
[![Docs](https://img.shields.io/badge/docs-orbitopt-111111)](https://zangjiucheng.github.io/orbitopt/docs/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)

</div>

**orbitopt** plans space missions on your computer. You ask for a route, such as Earth to Mars in 2028. It finds a cheap one, checks it with a second calculation, chooses a launch, flies the ascent and the arrival, and shows the mission in 3D. When its search method is too weak for your questions, it can evolve a better one. It is built on PyKEP, PyGMO, TudatPy and CuPy.

![The Earth to Mars route in Research with the flight and planet position checks](docs/assets/research-route.png)

## Quick start

From a repository checkout:

```bash
micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
micromamba activate orbitopt
pip install -e . --no-deps
orbitopt
```

The app opens on **Research**. Choose **Help › Tutorials › First Tour to Mars…** for a
[guided first tour](docs/quickstart.md#first-tour-in-the-app) (and more walkthroughs under
**Help › Tutorials**), or **New › Solve a tour** to choose your own route. The
[quickstart](docs/quickstart.md#installation) has the options for GPU, Windows and a
viewer without solvers.

## One project, step by step

```bash
orbitopt solve tour --planets earth,mars \
  --launch-from 2028-10-01 --launch-to 2029-03-01 -o runs/mars-2028
orbitopt solve launch runs/mars-2028 --site cape-canaveral --vehicle falcon-9 --payload-kg 1500
orbitopt solve ascent runs/mars-2028
orbitopt solve reliability runs/mars-2028
orbitopt solve arrival runs/mars-2028
orbitopt view runs/mars-2028/arrival.scene.json
```

The ascent needs a simulator that `python scripts/fetch_opentsiolkovsky.py` downloads.
[A project from start to finish](docs/project.md) explains each step and its result.

## Guides

- [A project from start to finish](docs/project.md): the whole process on one mission.
- [Improve the search method](docs/improve-method.md): evolve a search program and write a suite.
- [Other ways to run a mission](docs/mission-configs.md): Earth orbits and YAML configs.
- [Using Mission Control](docs/guide.md): pages, controls and shortcuts of the app.
- [Flight Lab](docs/flightlab.md): ascent and booster recovery in detail.
- [Rendezvous](docs/rendezvous.md), [multi-body orbits](docs/multibody.md) and [space environment](docs/space-environment.md).
- [Optimization problems in plain language](docs/agent/index.md).
- [All documentation](docs/docs.md) and the [API reference](docs/api.md).

Verification applies to declared models and tolerances. See
[verification](docs/verification.md) and
[Flight Lab fidelity](docs/flightlab.md#backend-identities-and-fidelity-levels)
for evidence boundaries and limitations.

## License

GPL-3.0-or-later · [License](LICENSE) · [Third-party notices](THIRD_PARTY.md).
Copyright © 2026 Jiucheng Zang.
