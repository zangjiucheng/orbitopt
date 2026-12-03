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

**orbitopt** is an open-source framework for orbital mechanics, trajectory optimization, and mission design. **Mission Control** visualizes trajectories, telemetry, and verification results. **Flight Lab** simulates launch, booster recovery, and orbital rendezvous with closed-loop GNC. **Optimization Studio** translates natural-language problems into mathematical formulations for numerical optimization. Built on PyKEP, PyGMO, TudatPy, and CuPy, orbitopt integrates GPU-accelerated computation with independent physical verification.

![Mission Control's Home page: three cards for Mission Control, Flight Lab and the Optimization Studio over an animated orbit diagram](docs/assets/mission-control-landing.png)

## Quick start

From a repository checkout:

```bash
micromamba create -n orbitopt -f envs/cpu.conda-lock.yml
micromamba activate orbitopt
pip install -e . --no-deps
orbitopt
```

See [installation](docs/quickstart.md#installation) for GPU, macOS, Windows
and viewer-only options. Use `orbitopt --help` for commands.

## Explore

- [Quickstart](docs/quickstart.md): run YAML mission configs and inspect outputs.
- [Mission Control](docs/guide.md): 3D view, timeline, telemetry and verification.
- [Multi-body studies](docs/multibody.md) and [space environment](docs/space-environment.md): CR3BP orbit families and force-model comparisons.
- [Flight Lab](docs/flightlab.md): ascent, recovery and run comparisons;
  [Vehicle view](docs/flightlab.md#vehicle-view) shows the catalog and flight overlays.
- [Orbital rendezvous](docs/rendezvous-quickstart.md): open the precomputed target and chaser replay, or build one from a sealed plan.
- [Closed-loop rendezvous](docs/rendezvous.md#closed-loop-guidance-e13): see navigation, feedback and safety-supervisor results.
- [Optimization Studio](docs/agent/studio.md): build and solve problems, [replay science cases](docs/agent/studio.md#replay-a-science-case), or [compare robust designs](docs/optimization/uncertainty.md#the-robust-optimization-studio).
- [Computed mission](docs/computed-mission.md): replay ascent and recovery,
  then propagate across TudatPy and G-FOLD environments;
  [Kourou/Starbase designs](docs/e5-08-new-vehicle-report.md) report remaining qualification gaps.
- [API reference](docs/api.md): Python interfaces, CLI commands and schemas.

Verification applies to declared models and tolerances. See
[verification](docs/verification.md) and
[Flight Lab fidelity](docs/flightlab.md#backend-identities-and-fidelity-levels)
for evidence boundaries and limitations.

## License

GPL-3.0-or-later · [License](LICENSE) · [Third-party notices](THIRD_PARTY.md).
Copyright © 2026 Jiucheng Zang.
