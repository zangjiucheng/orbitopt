---
title: Overview
nav_order: 1
permalink: /docs/
description: Guides, mission examples and engineering references for orbitopt.
---

# orbitopt documentation

Search trajectories, simulate launches from the pad to orbit, verify the
results and explore them in Mission Control.

| Start here | |
|---|---|
| [Quickstart](quickstart.md) | Install orbitopt and run a mission. |
| [Mission Control](guide.md) | Navigate the viewer, timeline and verification reports. |
| [Flight Lab](flightlab.md) | Simulate ascent and recovery, compare runs and inspect vehicle definitions against flown data. |
| [Computed missions](computed-mission.md) | Replay the RTLS references and choose the right evidence checks. |
| [Verification](verification.md) | Reports, kinds of evidence, benchmarks and convergence studies. |
| [Rendezvous](rendezvous.md) | Two-impulse replay, verification and closed-loop GNC studies. |
| [Optimization](optimization/index.md) | The optimization IR, its solvers and the verification guard. |
| [LLM-assisted optimization](agent/index.md) | Compile a statement into a problem, solve it in a verified loop, replay the run. |
| [Scientific experimentation](science/index.md) | Design experiments, compare surrogate predictions and replay recorded cases in Mission Control. |
| [Missions and examples](missions.md) | Explore modeled missions, validation and source data. |
| [API reference](api.md) | Look up Python interfaces, commands and schemas. |
| [Engineering](engineering.md) | Review implementation notes, benchmarks and tests. |

The [repository](https://github.com/zangjiucheng/orbitopt) contains the source,
schemas and examples.

See the [RTLS study index](computed-mission.md#e11-aerodynamic-rtls-closure)
for recovery results and their evidence limits.
