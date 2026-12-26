---
title: Other ways to run a mission
nav_order: 2.6
description: Launch into an Earth orbit, run a YAML mission config or compute a launch window.
---

# Other ways to run a mission

[A project](project.md) covers a trip between planets. This page covers the jobs that
do not start with such a route.

## Launch into an Earth orbit

You choose a rocket, a launch site, an orbit and a payload. OrbitOpt searches for the
steering, flies it, checks it and shows it in 3D. This needs the rocket simulator from
`python scripts/fetch_opentsiolkovsky.py`.

In the app, click **New › Launch to orbit** on the Research page, fill in the form and click
**Launch**. The page shows how far the search is, and you can stop it. The result has
the checks and a button that opens the flight in 3D.

`solve orbit` does the same in a terminal:

```bash
orbitopt solve orbit --site cape-canaveral --vehicle falcon-9 \
  --orbit 200x200@51.6 --date 2028-11-14 --payload-kg 5000 -o runs/leo
orbitopt view runs/leo/scene.json
```

`--orbit` takes the lowest and highest altitude in km and the inclination in degrees.
Without `--payload-kg` it runs three searches for the heaviest payload, which takes
about three times as long. The result says **WORKS** or **DOES NOT WORK**, with the
checks that failed.

Two rockets have a short name:

| `--vehicle` | What is flown |
|---|---|
| `falcon-9` | A rocket like Falcon 9. |
| `starship` | A rocket like the first Starship. The booster keeps propellant for its way back, but the way back is not flown. |

Both are built from public estimates and are not SpaceX data. Their payloads show what
the model can do, not what the real rocket can do. `--vehicle` also takes the name of
a packaged [Flight Lab](flightlab.md) vehicle or a vehicle file.

```bash
orbitopt solve orbit --site starbase --vehicle starship \
  --orbit 200x200@26.5 --date 2028-11-14 --payload-kg 20000 -o runs/starship
```

The upper stage burns once, so a high circular orbit can be out of reach. The same
rocket does not reach 400 by 400 km with this payload.

## Mission configs

A mission config is a YAML file that describes one mission. Check it, run it and open
the result:

```bash
orbitopt validate examples/mars2020_replay.yaml
orbitopt run examples/mars2020_replay.yaml
orbitopt view examples/mars2020_replay.yaml
```

`validate` checks the file and computes nothing. `run` computes the scene and its
reports. `view` opens the cached result, or computes it first.

| Kind | Mission |
|---|---|
| `mars-transfer` | Launch window, cruise and orbit insertion at Mars. |
| `geo-raising` | Transfer orbit to geostationary orbit. |
| `lunar-free-return` | Flight around the Moon and back without a burn. |
| `flight-lab` | An ascent in [Flight Lab](flightlab.md), such as [`mission_leo_two_stage.yaml`](../src/orbitopt/data/flightlab/mission_leo_two_stage.yaml). |
| `two-stage-leo` | The [reference mission](#two-stage-reference-mission) from the launch site to the parking orbit. |

Each kind has a schema in [`src/orbitopt/schemas/`](../src/orbitopt/schemas/) and
examples in [`examples/`](../examples/). An optional field that you leave out gets its
default value.

## Two-stage reference mission

This mission grades the whole chain in one report: the launch site, staging, orbit
insertion and the parking orbit.

```bash
orbitopt run src/orbitopt/data/mission_two_stage_leo.yaml
```

[Flight Lab](flightlab.md#mission-pipeline) describes the segments and the checks
between them.

## Launch windows

To find when a site passes under the orbit that you need, name the site and the
direction of departure:

```bash
orbitopt launch-window ksc --rla 9.6 --dla 23.4 --epoch 2020-07-30
```

## Built-in missions

```bash
orbitopt missions
orbitopt view mars
orbitopt export mars -o mars.json
```

`missions` lists the ids. [Examples and validation](examples.md) says what each one
models and how it compares with a real flight.

## Recorded ascent and booster return

The computed ascent with a return to the launch site has its own scripts. They need
the [landing environment](../envs/README.md).

```bash
python scripts/e505_reference.py verify
python scripts/e505_reference.py run --out runs/e505
python scripts/e505_reference.py compare runs/e505
```

They replay the recorded ascent and fly the booster's return again. The
[computed mission workflow](computed-mission.md) explains the result and its limits.
