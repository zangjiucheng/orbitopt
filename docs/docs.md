---
title: Overview
nav_order: 1
permalink: /docs/
description: What orbitopt does, how a project runs, and where each guide is.
---

# orbitopt documentation

orbitopt plans space missions on your computer. You ask a question, such as the
cheapest route to Jupiter. It searches for an answer, checks the answer with a second
calculation, and shows it in 3D.

## How a project runs

1. **Ask.** Name the planets and the launch dates. orbitopt searches for a low-cost route.
2. **Launch.** Choose a rocket and a site that can start the route.
3. **Fly the ascent.** A simulated rocket climbs to the parking orbit.
4. **Add errors.** Many flights with small errors show how much propellant to keep.
5. **Arrive.** The approach and a burn of real length end in the final orbit.
6. **Look and keep.** Play the mission in 3D. The project stays in one directory.

[A project from start to finish](project.md) does all six for a trip to Mars. If the
search itself is too weak for your questions, you can also
[improve the method](improve-method.md).

## Start here

| Guide | Use it to |
|---|---|
| [Quickstart](quickstart.md) | Install orbitopt and answer a first question. |
| [First Tour to Mars](quickstart.md#first-tour-in-the-app) | Follow the in-app tutorial, then read the route checks. |
| [In-app tutorials](guide.md#in-app-tutorials) | Guided walkthroughs for 3D view, Launch → Arrival, Optimize, Chat, Environment and Multi-body. |
| [A project from start to finish](project.md) | Learn the whole process on one mission. |
| [Improve the search method](improve-method.md) | Evolve a better search program, or write your own suite. |
| [Other ways to run a mission](mission-configs.md) | Launch into an Earth orbit, or run a YAML config. |
| [Using Mission Control](guide.md) | Look up the pages, controls and shortcuts of the app. |

## Special subjects

| Guide | Subject |
|---|---|
| [Flight Lab](flightlab.md) | Ascent and booster recovery in detail. |
| [Rendezvous](rendezvous.md) | Two spacecraft that meet in orbit. |
| [Multi-body astrodynamics](multibody.md) | Orbits near two large bodies, such as Earth and the Moon. |
| [Space environment](space-environment.md) | Forces other than gravity from a point. |
| [Optimization](optimization/index.md) | General mathematical problems and their solvers. |
| [LLM-assisted optimization](agent/index.md) | Such a problem from a description in plain language. |
| [Scientific experimentation](science/index.md) | Planned experiments and recorded cases. |

## Look things up

| Page | Content |
|---|---|
| [Verification](verification.md) | What the checks and reports mean. |
| [Missions and examples](missions.md) | The built-in missions and their data sources. |
| [Computed missions](computed-mission.md) | The recorded ascents with a booster return. |
| [API reference](api.md) | Python modules, commands and file schemas. |
| [Engineering](engineering.md) | Numerical methods, benchmarks and tests. |
